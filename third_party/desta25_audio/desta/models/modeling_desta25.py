
import os
import torch
import torch.nn as nn
import gc
import time
import numpy as np
from collections import OrderedDict
import logging

from dataclasses import dataclass
from typing import List, Optional, Tuple
from desta.utils.audio import AudioSegment
from transformers import AutoTokenizer, AutoProcessor
from transformers import PretrainedConfig, PreTrainedModel, AutoModelForCausalLM, AutoConfig
from transformers.models.bert.modeling_bert import BertEncoder
from transformers import WhisperForConditionalGeneration, BertConfig
from transformers.models.whisper import WhisperConfig
from safetensors.torch import load_file


def _prepare_audio_context_and_start_positions(
                                             token_list,
                                             audio_locator,
                                             audio_size_list,
                                             transcription_size_list,
                                             placeholder_token
        ):
        assert len(audio_size_list) == len(transcription_size_list), f"audio_size_list and transcription_size_list must have the same length, audio_size_list: {audio_size_list}, transcription_size_list: {transcription_size_list}"

        result = []
        start_positions = []
        for x in token_list:
            if x == audio_locator:
                # start_positions.append(len(result))
                transcription_size = transcription_size_list.pop(0)
                audio_size = audio_size_list.pop(0)

                # result.extend(transcription)
                start_positions.append(len(result))
                result.extend([placeholder_token] * (audio_size))
                result.extend([placeholder_token] * (transcription_size))
            else:
                result.append(x)
                
        return result, start_positions


class QformerConnector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Handle different Whisper model architectures
        # For OpenAI Whisper models
        if self.config.encoder_model_id == "openai/whisper-medium":
            self.config.target_layer_ids = [5, 11, 17, 23]
        elif self.config.encoder_model_id == "openai/whisper-small":
            self.config.target_layer_ids = [2, 5, 8, 11]
        elif self.config.encoder_model_id == "openai/whisper-tiny":
            self.config.target_layer_ids = [0, 1, 2, 3]
        elif self.config.encoder_model_id == "openai/whisper-large-v3":
            self.config.target_layer_ids = [7, 15, 23, 31]
        # For custom/local Whisper models (including AI4Bharat Indic Whisper)
        elif hasattr(self.config, 'whisper_local_weights') and self.config.whisper_local_weights:
            # Determine layer configuration based on model path
            model_path_lower = str(self.config.whisper_local_weights).lower()
            if "medium" in model_path_lower:
                self.config.target_layer_ids = [5, 11, 17, 23]  # Same as openai/whisper-medium
            elif "small" in model_path_lower:
                self.config.target_layer_ids = [2, 5, 8, 11]  # Same as openai/whisper-small
            elif "large" in model_path_lower:
                self.config.target_layer_ids = [7, 15, 23, 31]  # Same as openai/whisper-large
            else:
                # Default to medium configuration for unknown custom models
                self.config.target_layer_ids = [5, 11, 17, 23]
            print(f"🔧 Custom Whisper model: {len(self.config.target_layer_ids)} target layers configured")
        else:
            raise NotImplementedError(f"model_id {self.config.encoder_model_id} not implemented")

        # Validate target_layer_ids against actual model depth (to be done after model loading)
        # This is a placeholder - actual validation happens in WhisperPerception after model is loaded


        self.layer_prompts = nn.ParameterList([
            nn.Parameter(torch.randn(1, self.config.prompt_size, self.config.encoder_config.d_model)) for _ in range(len(self.config.target_layer_ids))]
        )

        self.layer_weights = nn.Parameter(torch.zeros(self.config.prompt_size, len(self.config.target_layer_ids), dtype=torch.float))

        if self.config.connector_mode == "qformer_1":
            # init Qformerblock
            qformer_config = BertConfig()
            qformer_config.num_hidden_layers = self.config.qformer_num_hidden_layers
            qformer_config.num_attention_heads = self.config.encoder_config.encoder_attention_heads
            qformer_config.hidden_size = self.config.encoder_config.d_model
            qformer_config.add_cross_attention = True
            qformer_config.is_decoder = True
            qformer_config._attn_implementation = "eager"

            self.qformer = BertEncoder(qformer_config)
            self.proj = nn.Sequential(
                    nn.LayerNorm(self.config.encoder_config.d_model),
                    nn.Linear(self.config.encoder_config.d_model, self.config.llm_config.hidden_size) # project to llm hidden size
                )
                
            # Load QFormer weights if available
            qformer_local = getattr(self.config, "qformer_local_weights", None)
            if qformer_local and os.path.exists(qformer_local):
                print(f"🔧 Loading QFormer weights from {qformer_local}")
                try:
                    if qformer_local.endswith('.safetensors'):
                        state = load_file(qformer_local)
                    else:
                        state = torch.load(qformer_local, map_location="cpu")
                    missing, unexpected = self.qformer.load_state_dict(state, strict=False)
                    if missing or unexpected:
                        print(f"   QFormer loading: {len(missing)} missing, {len(unexpected)} unexpected keys")
                    else:
                        print(f"   ✅ QFormer weights loaded successfully")
                except Exception as e:
                    print(f"   ❌ Failed to load QFormer weights: {e}")
        else:
            raise NotImplementedError(f"connector_mode {self.config.connector_mode} not implemented")
        

    def forward(self, encoder_hidden_states):
        """
        input: 
            encoder_hidden_states: layerwise hidden states from the encoder
        """
        layer_prompt_outputs = []
        for idx, encoder_hidden_state in enumerate(encoder_hidden_states):
            if idx in self.config.target_layer_ids:
                layer_prompt = self.layer_prompts[self.config.target_layer_ids.index(idx)].expand(encoder_hidden_state.size(0), -1, -1)
                qformer_output = self.qformer(
                    hidden_states=layer_prompt,
                    encoder_hidden_states=encoder_hidden_state,
                )
                layer_prompt_output = qformer_output.last_hidden_state
                layer_prompt_outputs.append(layer_prompt_output)
        
        layer_prompt_outputs = torch.stack(layer_prompt_outputs, dim=0)
        layer_prompt_outputs = layer_prompt_outputs.permute(1, 2, 0, 3)
        self.norm_weights = torch.nn.functional.softmax(self.layer_weights, dim=-1).unsqueeze(-1)
        output = (layer_prompt_outputs * self.norm_weights).sum(dim=2) # (b, prompt_size, d_llm)
        
        # 🔧 Ensure consistent dtype for projection layer
        # Some models load in different dtypes, we need consistency for matrix multiplication
        proj_weight_dtype = next(self.proj.parameters()).dtype
        if output.dtype != proj_weight_dtype:
            output = output.to(proj_weight_dtype)
            
        output = self.proj(output)
        
        return output

@dataclass
class GenerationOutput():
    audios: List[Tuple[str, Optional[str]]]  # List of (audio_path, transcription)
    generated_ids: List[List[int]]  # List of token lists
    text: List[str]

class WhisperPerception(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        whisper_local = getattr(self.config, "whisper_local_weights", None)
        if whisper_local and os.path.isdir(whisper_local):
            print(f"  🔧 Loading local Whisper model from: {whisper_local}")
            self.whisper = self._load_local_whisper_model(whisper_local)
        elif whisper_local and os.path.isfile(whisper_local):
            print(f"  🔧 Loading Whisper weights from file: {whisper_local}")
            self.whisper = self._load_whisper_from_file(whisper_local)
        else:
            print(f"  🔧 Loading Whisper from HuggingFace: {self.config.encoder_model_id}")
            self.whisper = WhisperForConditionalGeneration.from_pretrained(
                self.config.encoder_model_id, cache_dir=os.getenv("HF_HOME")
            )
        
        # Create connector first, then sync config
        self.connector = QformerConnector(config)
        
        # 🔧 Conditionally remove Whisper decoder to save memory if flag is set
        if getattr(self.config, 'remove_whisper_decoder', False):
            print("  🔧 remove_whisper_decoder flag is set to True")
            self._remove_whisper_decoder()
        
        # 🔧 Sync config with actual model weights after loading
        self._sync_config_with_model_weights()
    
    def _sync_config_with_model_weights(self):
        """Ensure config matches the actual loaded model weights"""
        try:
            # Get actual mel bins from conv1 layer weights - this is the SINGLE source of truth
            actual_mel_bins = int(self.whisper.model.encoder.conv1.weight.shape[1])
            
            # Log if we're overriding config values
            config_mel_bins = getattr(self.config.encoder_config, "num_mel_bins", None)
            if config_mel_bins != actual_mel_bins:
                print(f"    ⚠️ Overriding config num_mel_bins {config_mel_bins} → {actual_mel_bins}")
            
            # Update both the Whisper config and DeSTA config
            self.whisper.config.num_mel_bins = actual_mel_bins
            if hasattr(self.config, 'encoder_config'):
                self.config.encoder_config.num_mel_bins = actual_mel_bins
                
            print(f"    ✅ Synced num_mel_bins to actual model weights: {actual_mel_bins}")
            
            # Also sync other critical dimensions
            actual_d_model = int(self.whisper.model.encoder.conv1.weight.shape[0])
            if hasattr(self.config, 'encoder_config'):
                self.config.encoder_config.d_model = actual_d_model
            
            # Validate target layer IDs against actual model depth
            max_layer_idx = len(self.whisper.model.encoder.layers) - 1
            for i in self.connector.config.target_layer_ids:
                if not (0 <= i <= max_layer_idx):
                    raise ValueError(f"target_layer_id {i} out of range for encoder depth {max_layer_idx+1}")
            
            # QoL logs to prove sync happened
            print("    🔎 conv1.in_ch:", self.whisper.model.encoder.conv1.weight.shape[1])
            print("    🔎 encoder_config.num_mel_bins:", self.config.encoder_config.num_mel_bins)
                
        except Exception as e:
            print(f"    ⚠️ Could not sync config with model weights: {e}")

    def _remove_whisper_decoder(self):
        """Remove Whisper decoder to save memory during training (encoder-only mode)"""
        if hasattr(self.whisper, 'model') and hasattr(self.whisper.model, 'decoder'):
            print("🗑️ Removing Whisper decoder to save memory (encoder-only mode)")
            del self.whisper.model.decoder
            
            # Also remove projection output layer if it exists
            if hasattr(self.whisper, 'proj_out'):
                del self.whisper.proj_out
                
            # Clean up memory
            import gc
            gc.collect()
            print("✅ Whisper decoder removed successfully")
        else:
            print("⚠️ Whisper decoder not found or already removed")
    
    def _has_whisper_decoder(self):
        """Check if Whisper decoder is available for ASR"""
        return (hasattr(self.whisper, 'model') and 
                hasattr(self.whisper.model, 'decoder'))

    def _sanitize_state_dict(self, state_dict):
        if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
            state_dict = state_dict['state_dict']
        if 'model' in state_dict and isinstance(state_dict['model'], dict):
            state_dict = state_dict['model']
        
        new_state = {}
        sample_keys = list(state_dict.keys())[:3]
        print(f"    🔧 Checkpoint sample keys: {sample_keys}")
        
        # Check if keys need "model." prefix added or removed
        has_model_prefix = any(k.startswith('model.') for k in sample_keys)
        has_encoder_decoder_only = any(k.startswith('encoder.') or k.startswith('decoder.') for k in sample_keys)
        
        print(f"    🔧 has_model_prefix: {has_model_prefix}, has_encoder_decoder_only: {has_encoder_decoder_only}")
        
        for k, v in state_dict.items():
            nk = k
            
            # Remove common prefixes first
            if nk.startswith('module.'):
                nk = nk[len('module.') :]
            
            # Handle model prefix logic
            if has_model_prefix:
                # Keep model. prefix (checkpoint already has it - don't remove!)
                # This is the case for our Indic Whisper: model.encoder.*
                pass  # Keep the key as is
            elif has_encoder_decoder_only:
                # Add model. prefix (checkpoint has encoder.* but model expects model.encoder.*)
                if nk.startswith('encoder.') or nk.startswith('decoder.'):
                    nk = 'model.' + nk
            else:
                # Fallback: remove model. prefix (original behavior for other cases)
                if nk.startswith('model.'):
                    nk = nk[len('model.') :]
            
            new_state[nk] = v
            
        print(f"    🔧 After sanitization sample: {list(new_state.keys())[:3]}")
        return new_state

    def _ensure_safetensors(self, local_path):
        """Convert pytorch_model.bin to model.safetensors for faster loading (always recreate for local models)"""
        bin_path = os.path.join(local_path, 'pytorch_model.bin')
        safe_path = os.path.join(local_path, 'model.safetensors')

        if not os.path.exists(bin_path):
            return  # nothing to do if no pytorch_model.bin

        if not getattr(self.config, 'whisper_autoconvert_to_safetensors', True):
            return

        # Delete existing safetensors file to ensure clean replacement
        if os.path.exists(safe_path):
            print('  🗑️ Removing existing model.safetensors to ensure clean replacement...')
            os.remove(safe_path)
        
        # Create new safetensors file with full model (including decoder) for inference
        print('  🔄 Creating model.safetensors with full model weights (including decoder)...')
        try:
            from safetensors.torch import save_file
            
            raw_state = torch.load(bin_path, map_location='cpu', weights_only=True)
            clean_state = self._sanitize_state_dict(raw_state)

            # Keep ALL weights including decoder (needed for inference)
            # Log some key information about what we're saving
            encoder_keys = [k for k in clean_state.keys() if 'encoder' in k]
            decoder_keys = [k for k in clean_state.keys() if 'decoder' in k]
            print(f"    📊 Saving {len(encoder_keys)} encoder keys, {len(decoder_keys)} decoder keys")
            
            save_file(clean_state, safe_path)
            del raw_state, clean_state
            gc.collect()
            
            # Verify the conversion worked
            safe_size = os.path.getsize(safe_path) / (1024**3)
            print(f'  ✅ Created model.safetensors (full model with encoder+decoder, {safe_size:.2f} GB)')
            
        except ImportError:
            print('  ⚠️ safetensors not installed, keeping pytorch_model.bin')
        except Exception as e:
            print(f'  ⚠️ safetensors conversion failed: {e}')

    def _load_local_whisper_model(self, local_path):
        has_pytorch_model = os.path.exists(os.path.join(local_path, 'pytorch_model.bin'))
        has_config = os.path.exists(os.path.join(local_path, 'config.json'))
        has_safetensors = os.path.exists(os.path.join(local_path, 'model.safetensors'))
        pth_files = [f for f in os.listdir(local_path) if f.endswith('.pth') and not f.startswith('rng_state')]
        force_manual = getattr(self.config, 'whisper_force_manual_load', False)
        
        # OLD CODE: Always ensure fresh safetensors for local models (to include full model with decoder)
        # Commented out: Now we only create safetensors when using Strategy 1
        # if has_config and has_pytorch_model:
        #     try:
        #         self._ensure_safetensors(local_path)
        #         has_safetensors = os.path.exists(os.path.join(local_path, 'model.safetensors'))  # Recheck after conversion
        #         print(f'  ✅ Safetensors conversion completed, preferring Strategy 1')
        #     except Exception as e:
        #         print(f'  ⚠️ safetensors conversion skipped: {e}')
        
        print(f'  🔧 Loading preferences: force_manual={force_manual}')
        print('Local Whisper directory contents:')
        print(f"    - config.json: {'✅' if has_config else '❌'}")
        print(f"    - pytorch_model.bin: {'✅' if has_pytorch_model else '❌'}")
        print(f"    - model.safetensors: {'✅' if has_safetensors else '❌'}")
        print(f"    - .pth files: {len(pth_files)}")
        
        if has_pytorch_model:
            model_size = os.path.getsize(os.path.join(local_path, 'pytorch_model.bin')) / (1024**3)
            print(f"    - Model size: {model_size:.2f} GB")

        # Strategy 0: Fast manual loading (RECOMMENDED for large files)
        if has_config and has_pytorch_model and force_manual:
            try:
                print('  Strategy 0: Fast manual loading (optimized for large files)')
                t0 = time.time()
                
                try:
                    local_cfg = WhisperConfig.from_pretrained(local_path)
                except Exception:
                    from transformers.models.whisper.configuration_whisper import WhisperConfig as _WC
                    local_cfg = _WC.from_json_file(os.path.join(local_path, 'config.json'))
                
                print(f"    Config loaded in {time.time() - t0:.2f}s")
                
                model = WhisperForConditionalGeneration(local_cfg)
                print(f"    Architecture created in {time.time() - t0:.2f}s")
                
                print('    Loading weights...')
                raw_state = torch.load(
                    os.path.join(local_path, 'pytorch_model.bin'), 
                    map_location='cpu',
                    weights_only=True 
                )
                print(f"    Weights loaded from disk in {time.time() - t0:.2f}s")
                
                clean_state = self._sanitize_state_dict(raw_state)
                missing, unexpected = model.load_state_dict(clean_state, strict=False)
                print(f"    Strategy 0 completed in {time.time() - t0:.2f}s")
                print(f"    Missing: {len(missing)}, Unexpected: {len(unexpected)}")
                
                if missing or unexpected:
                    print(f"    🔍 Weight loading details:")
                    if missing:
                        print(f"      Missing keys (first 5): {missing[:5]}")
                    if unexpected:
                        print(f"      Unexpected keys (first 5): {unexpected[:5]}")
                
                # Verify weights are loaded
                conv1_weight = model.model.encoder.conv1.weight
                conv1_bias = getattr(model.model.encoder.conv1, 'bias', None)
                embed_pos = model.model.encoder.embed_positions.weight
                print(f"    ✅ Weight verification:")
                print(f"      conv1.weight: shape={conv1_weight.shape}, sum={float(conv1_weight.sum()):.2f}")  # type: ignore
                if conv1_bias is not None:
                    print(f"      conv1.bias: shape={conv1_bias.shape}, sum={float(conv1_bias.sum()):.2f}")  # type: ignore
                print(f"      embed_positions: shape={embed_pos.shape}, sum={float(embed_pos.sum()):.2f}")  # type: ignore
                
                del raw_state, clean_state
                gc.collect()
                
                return model
            except Exception as e:
                print(f"  ❌ Strategy 0 failed: {e}")

        # Strategy 1: Optimized from_pretrained (FAST + STABLE with safetensors)
        if has_config and (has_safetensors or has_pytorch_model) and not force_manual:
            try:
                # Create or refresh safetensors only for Strategy 1
                if not has_safetensors and has_pytorch_model:
                    print('  🔧 Strategy 1: Creating safetensors for optimized loading...')
                    try:
                        self._ensure_safetensors(local_path)
                        has_safetensors = os.path.exists(os.path.join(local_path, 'model.safetensors'))
                    except Exception as e:
                        print(f'  ⚠️ Safetensors creation failed: {e}, using pytorch_model.bin')
                
                use_safetensors = has_safetensors
                strategy_desc = f"{'safetensors' if use_safetensors else 'pytorch_model.bin'}"
                print(f'  Strategy 1: Optimized from_pretrained (using {strategy_desc})')
                t0 = time.time()
                
                model = WhisperForConditionalGeneration.from_pretrained(
                    local_path,
                    cache_dir=os.getenv('HF_HOME'),
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                    device_map=None,  
                    use_safetensors=use_safetensors, 
                    trust_remote_code=False,
                )
                
                # Optimize attention implementation for faster inference
                try:
                    model.config._attn_implementation = "eager"
                except Exception:
                    pass
                
                print(f"    ✅ Strategy 1 completed in {time.time() - t0:.2f}s")
                
                # Quick verification with NaN/inf handling
                conv1_weight = model.model.encoder.conv1.weight
                embed_pos = model.model.encoder.embed_positions.weight
                
                conv1_sum = float(conv1_weight.sum())  # type: ignore
                embed_sum = float(embed_pos.sum())  # type: ignore
                
                # Check for inf/nan values and provide safer reporting
                conv1_status = "OK" if torch.isfinite(conv1_weight).all() else "HAS_INF/NAN"  # type: ignore
                embed_status = "OK" if torch.isfinite(embed_pos).all() else "HAS_INF/NAN"  # type: ignore
                
                print(f"    🔍 Quick verification: conv1_weight sum={conv1_sum:.2f} ({conv1_status}), embed_pos sum={embed_sum:.2f} ({embed_status})")
                
                return model
            except Exception as e:
                print(f'  ❌ Strategy 1 failed: {e}')

        # Strategy 2: Base + manual (backup)
        if has_pytorch_model:
            try:
                print('  Strategy 2: Base architecture + manual loading')
                base_model_id = self.config.encoder_model_id
                base = WhisperForConditionalGeneration.from_pretrained(
                    base_model_id, 
                    cache_dir=os.getenv('HF_HOME'), 
                    low_cpu_mem_usage=True
                )
                
                print('    Loading custom weights...')
                raw_state = torch.load(
                    os.path.join(local_path, 'pytorch_model.bin'), 
                    map_location='cpu',
                    weights_only=True
                )
                clean_state = self._sanitize_state_dict(raw_state)
                missing, unexpected = base.load_state_dict(clean_state, strict=False)
                print(f'    Done Strategy 2 completed (missing={len(missing)}, unexpected={len(unexpected)})')
                
                del raw_state, clean_state
                gc.collect()
                
                return base
            except Exception as e:
                print(f'  Error Strategy 2 failed: {e}')

        # Strategy 3: .pth fallback
        if pth_files:
            try:
                print('  Strategy 3: .pth file fallback')
                base = WhisperForConditionalGeneration.from_pretrained(
                    self.config.encoder_model_id, 
                    cache_dir=os.getenv('HF_HOME'), 
                    low_cpu_mem_usage=True
                )
                pth_files.sort(key=lambda f: os.path.getsize(os.path.join(local_path, f)), reverse=True)
                raw_state = torch.load(os.path.join(local_path, pth_files[0]), map_location='cpu')
                clean_state = self._sanitize_state_dict(raw_state)
                missing, unexpected = base.load_state_dict(clean_state, strict=False)
                print(f'    Strategy 3 completed (missing={len(missing)}, unexpected={len(unexpected)})')
                return base
            except Exception as e:
                print(f'  ❌ Strategy 3 failed: {e}')

        print('  ⚠️  All strategies failed, falling back to base HF model')
        return WhisperForConditionalGeneration.from_pretrained(
            self.config.encoder_model_id, 
            cache_dir=os.getenv('HF_HOME'),
            low_cpu_mem_usage=True
        )

    def _load_whisper_from_file(self, file_path):
        try:
            base = WhisperForConditionalGeneration.from_pretrained(self.config.encoder_model_id, cache_dir=os.getenv('HF_HOME'))
            raw_state = torch.load(file_path, map_location='cpu')
            clean_state = self._sanitize_state_dict(raw_state)
            missing, unexpected = base.load_state_dict(clean_state, strict=False)
            print(f'  ✅ Single file load completed (missing={len(missing)}, unexpected={len(unexpected)})')
            return base
        except Exception as e:
            print(f'  ❌ Single file load failed: {e}; reverting to HF model')
            return WhisperForConditionalGeneration.from_pretrained(self.config.encoder_model_id, cache_dir=os.getenv('HF_HOME'))

    def forward(self, input_features, attention_mask=None, transcription_embeddings_list=None, **kwargs):
        bs = input_features.size(0)

        audio_features = self.forward_whisper(input_features=input_features, transcription_embeddings_list=transcription_embeddings_list)
        speech_feature_lengths = [self.config.prompt_size] * audio_features.size(0) # (b, )
        
        return audio_features, speech_feature_lengths


    def forward_whisper(self, input_features, attention_mask=None, transcription_embeddings_list=None, **kwargs):
        """
        
        """
        bs = input_features.size(0)
        
        # 🔒 Check mel-bin dimension compatibility first
        expected_mel_bins = int(self.whisper.model.encoder.conv1.weight.shape[1])
        got_mel_bins = int(input_features.shape[1])
        if got_mel_bins != expected_mel_bins:
            raise RuntimeError(
                f"Mel-bin dimension mismatch: Whisper model expects {expected_mel_bins} mel bins, "
                f"but processor produced {got_mel_bins} mel bins. "
                f"Input shape: {input_features.shape}, Expected: [batch, {expected_mel_bins}, seq_len]. "
                f"This usually happens when:\n"
                f"  1. Custom Whisper model has different mel_bins than standard (80)\n" 
                f"  2. Processor config doesn't match model weights\n"
                f"  3. Local model config wasn't loaded properly\n"
                f"Fix: Ensure processor.feature_extractor.n_mels == {expected_mel_bins}"
            )
        
        expected_seq_length = (
            self.whisper.model.encoder.config.max_source_positions
            * self.whisper.model.encoder.conv1.stride[0]
            * self.whisper.model.encoder.conv2.stride[0]
        )
        got = int(input_features.shape[-1])
        if got != expected_seq_length:
            raise ValueError(
                f"Wrong #frames: got {got}, need {expected_seq_length}. "
                f"Set processor padding/truncation so that after two conv strides "
                f"(x{self.whisper.model.encoder.conv1.stride[0]} and x{self.whisper.model.encoder.conv2.stride[0]}) "
                f"the encoder sees exactly max_source_positions={self.whisper.model.encoder.config.max_source_positions} frames."
            )
        
        # Ensure input dtype matches model weights (important for mixed precision)
        model_dtype = next(self.whisper.model.encoder.parameters()).dtype
        if input_features.dtype != model_dtype:
            input_features = input_features.to(model_dtype)
            print(f"    🔧 Audio features converted: {input_features.dtype} -> {model_dtype}")

        inputs_embeds = nn.functional.gelu(self.whisper.model.encoder.conv1(input_features))
        inputs_embeds = nn.functional.gelu(self.whisper.model.encoder.conv2(inputs_embeds))

        inputs_embeds = inputs_embeds.permute(0, 2, 1)
        embed_pos = self.whisper.model.encoder.embed_positions.weight[:self.whisper.model.encoder.config.max_source_positions, :] # @kehan

        hidden_states = inputs_embeds + embed_pos
        features_length = hidden_states.size(1)

        if self.config.connector_mode == "qformer_1":
            layer_prompt_outputs = []
            for idx, encoder_layer in enumerate(self.whisper.model.encoder.layers):
                
                layer_outputs = encoder_layer(
                    hidden_states,
                    attention_mask=None,
                    layer_head_mask=None,
                    output_attentions=None,
                )
                hidden_states = layer_outputs[0]

                if idx in self.connector.config.target_layer_ids:
                    # use different prompt for different layers
                    layer_prompt = self.connector.layer_prompts[self.connector.config.target_layer_ids.index(idx)].expand(bs, -1, -1)
                    
                    # Qformer is a BERTEncoder(but set to decoder) from huggingface Transformers
                    qformer_output = self.connector.qformer(
                        layer_prompt,
                        encoder_hidden_states=hidden_states,
                    )
                    
                    layer_prompt_output = qformer_output.last_hidden_state[:, :self.config.prompt_size, :] # (b, prompt_size, d_model)
                    layer_prompt_outputs.append(layer_prompt_output) # list of (b, prompt_size, d_model)

            layer_prompt_outputs = torch.stack(layer_prompt_outputs, dim=0) # (layer, b, prompt_size, d_model)
            layer_prompt_outputs = layer_prompt_outputs.permute(1, 2, 0, 3) # (b, prompt_size, layer, d_model)
            
            self.norm_weights = torch.nn.functional.softmax(self.connector.layer_weights, dim=-1).unsqueeze(-1) # (prompt_size, layer, 1)
            prompt_output = (layer_prompt_outputs * self.norm_weights).sum(dim=2) # (b, prompt_size, d_model)
            assert prompt_output.size(1) == self.config.prompt_size, prompt_output.size()
            
            # 🔧 Ensure dtype consistency before projection layer
            proj_weight_dtype = next(self.connector.proj.parameters()).dtype
            if prompt_output.dtype != proj_weight_dtype:
                prompt_output = prompt_output.to(proj_weight_dtype)
            
            prompt_output = self.connector.proj(prompt_output)
            
            return prompt_output

        else:
            raise NotImplementedError(f"mode {self.config.connector_mode} not implemented")
    
    



class DeSTA25Config(PretrainedConfig):
    model_type = "desta25"

    def __init__(self, 
                 llm_model_id="DeSTA-ntu/Llama-3.1-8B-Instruct",
                 encoder_model_id="openai/whisper-large-v3",
                 connector_mode="qformer_1", 
                 qformer_num_hidden_layers=2, 
                 prompt_size=64, 
                 use_lora=False,
                 audio_locator="<|AUDIO|>",
                 placeholder_token="<|reserved_special_token_87|>",
                 whisper_local_weights=None,
                 llm_local_weights=None,
                 qformer_local_weights=None,
                 whisper_force_manual_load=False,
                 whisper_autoconvert_to_safetensors=True,
                 remove_whisper_decoder=False,
                 use_vad_alpha_beta=True,
                 default_alpha=1.0,
                 default_beta=1.0,
                 **kwargs):
        
        super().__init__(**kwargs)

        self.llm_model_id = llm_model_id
        self.encoder_model_id = encoder_model_id
        self.connector_mode = connector_mode
        self.qformer_num_hidden_layers = qformer_num_hidden_layers
        self.prompt_size = prompt_size

        self.audio_locator = audio_locator
        self.placeholder_token = placeholder_token

        # Add local weights paths
        self.whisper_local_weights = whisper_local_weights
        self.llm_local_weights = llm_local_weights  
        self.qformer_local_weights = qformer_local_weights
        self.whisper_force_manual_load = whisper_force_manual_load
        self.whisper_autoconvert_to_safetensors = whisper_autoconvert_to_safetensors
        self.remove_whisper_decoder = remove_whisper_decoder
        
        # 🔧 VAD-driven alpha/beta scaling configuration
        self.use_vad_alpha_beta = use_vad_alpha_beta  # If False, use default_alpha and default_beta
        self.default_alpha = default_alpha  # Default transcription weight (used when use_vad_alpha_beta=False)
        self.default_beta = default_beta    # Default continuous audio weight (used when use_vad_alpha_beta=False)

        # Load configs (prioritize local paths if available)
        if self.llm_local_weights and os.path.isdir(self.llm_local_weights):
            self.llm_config = AutoConfig.from_pretrained(self.llm_local_weights)
        else:
            self.llm_config = AutoConfig.from_pretrained(self.llm_model_id)
            
        if self.whisper_local_weights and os.path.isdir(self.whisper_local_weights):
            self.encoder_config = AutoConfig.from_pretrained(self.whisper_local_weights)
        else:
            self.encoder_config = AutoConfig.from_pretrained(self.encoder_model_id)

        self.use_lora = use_lora

        self.info = "Ｄｅｓｔａ２。５ Ａｕｄｉｏ"



class DeSTA25AudioModel(PreTrainedModel):
    config_class = DeSTA25Config

    def __init__(self, config, cache_dir=None, token=None, **kwargs):
        super().__init__(config, **kwargs)

        self.config = config

        token = token if token else os.getenv("HF_TOKEN")
        cache_dir = cache_dir if cache_dir else os.getenv("HF_HOME")

        self.audio_locator = config.audio_locator
        self.placeholder_token = config.placeholder_token

        # Load LLM model (prioritize local if available)
        llm_local = getattr(self.config, "llm_local_weights", None)
        if llm_local:
            if os.path.isdir(llm_local):
                print(f"🔧 Loading local LLM from: {llm_local}")
                self.llm_model = AutoModelForCausalLM.from_pretrained(
                    llm_local,
                    dtype=torch.bfloat16,
                    cache_dir=cache_dir,
                    token=token,
                )
            elif llm_local.endswith((".pth", ".pt")):
                print(f"🔧 Loading LLM weights from file: {llm_local}")
                self.llm_model = AutoModelForCausalLM.from_config(self.config.llm_config)
                state = torch.load(llm_local, map_location="cpu")
                if "model" in state:
                    state = state["model"]
                elif "state_dict" in state:
                    state = state["state_dict"]
                missing, unexpected = self.llm_model.load_state_dict(state, strict=False)
                self.llm_model.to(torch.bfloat16)
                if missing or unexpected:
                    print(f"   LLM loading: {len(missing)} missing, {len(unexpected)} unexpected keys")
            else:
                raise ValueError("llm_local_weights must be a directory or a .pth/.pt file")
        else:
            print(f"🔧 Loading LLM from HuggingFace: {self.config.llm_model_id}")
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model_id,
                dtype=torch.bfloat16,
                cache_dir=cache_dir,
                token=token,
            )

        if self.config.use_lora:
            from peft import LoraConfig, get_peft_model

            lora_config = LoraConfig(
                r=16,
                lora_alpha=16,
                lora_dropout=0.1,
                target_modules=["q_proj", "k_proj", "v_proj"],
            )
            self.llm_model = get_peft_model(self.llm_model, lora_config).base_model.model
        
        print(f"🔧 Loading Audio encoder from {self.config.encoder_model_id}")
        self.perception = WhisperPerception(self.config)

        # 🔧 CRITICAL: Make the connector's proj layer match LLM dtype to avoid dtype mismatches
        llm_dtype = next(self.llm_model.parameters()).dtype
        self.perception.connector.proj = self.perception.connector.proj.to(
            device=self.device, dtype=llm_dtype
        )
        print(f"✅ Aligned connector projection dtype with LLM: {llm_dtype}")

        # Sanity check dtype alignment
        print("LLM dtype:", next(self.llm_model.parameters()).dtype)
        print("Proj dtype:", next(self.perception.connector.proj.parameters()).dtype)
        print("Whisper dtype:", next(self.perception.whisper.parameters()).dtype)

        self.configure_trainable_parameters()

    def _device(self):
        """Get device of the model parameters"""
        return next(self.parameters()).device

    @property
    def device(self):
        """Get device of the model parameters"""
        return next(self.parameters()).device

    def _has_whisper_decoder_available(self):
        """Check if Whisper decoder is available for ASR transcription"""
        return (hasattr(self, 'perception') and 
                hasattr(self.perception, 'whisper') and
                self.perception._has_whisper_decoder())
    
    def _speech_ratio_from_ts(self, speech_ts, total_len_samples: int, sr: int = 16000) -> float:
        """
        Compute the ratio of speech samples to total samples from VAD timestamps.
        
        Args:
            speech_ts: List of VAD segments with {"start": int, "end": int} in samples
            total_len_samples: Total length of audio in samples
            sr: Sample rate (default 16000)
            
        Returns:
            float: Ratio between 0.0 and 1.0 representing proportion of speech
        """
        if total_len_samples <= 0:
            return 0.0
        
        voiced = 0
        for seg in speech_ts:
            # seg may be dict({"start": int_samples, "end": int_samples})
            s = int(seg.get("start", 0))
            e = int(seg.get("end", 0))
            if e > s:
                voiced += (e - s)
        
        # Clamp voiced to valid range
        voiced = max(0, min(voiced, total_len_samples))
        return float(voiced) / float(total_len_samples)
    
    def _alpha_beta_policy(self, speech_ratio: float, has_decoder: bool, has_transcription: bool) -> Tuple[float, float]:
        """
        Determine alpha (transcription weight) and beta (continuous audio weight) based on speech ratio.
        
        Args:
            speech_ratio: Ratio of speech samples (0.0 to 1.0)
            has_decoder: Whether Whisper decoder is available
            has_transcription: Whether transcription text is available
            
        Returns:
            Tuple[float, float]: (alpha, beta) scaling factors
        """
        
        # Priority: if no decoder or no transcription, use continuous features only
        # if not has_decoder or not has_transcription:
        #     return 0.0, 1.0
        
        # Clamp ratio to valid range
        r = max(0.0, min(1.0, speech_ratio))
        
        # Thresholded rules based on speech ratio
        if r < 0.05:
            return 0.0, 1.0
        elif r < 0.30:
            return 0.30, 0.90
        elif r < 0.60:
            return 0.70, 0.70
        elif r < 0.85:
            return 0.90, 0.20
        else:
            return 0.90, 0.10

    def forward(self, input_ids,
                attention_mask, 
                batch_features, 
                batch_transcription_ids,
                batch_start_positions,
                labels=None,
                **kwargs):
        
        inputs_embeds = self._prepare_inputs_for_llm(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            batch_features=batch_features,
            batch_transcription_ids=batch_transcription_ids, 
            batch_start_positions=batch_start_positions
        )


        outputs = self.llm_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )
        return outputs 

    def _prepare_inputs_for_llm(self, 
                               input_ids,           # Text tokens: [batch_size, seq_len], llm prompt text tokenized
                               attention_mask,      # Attention mask for text
                               batch_features,      # Audio mel spectrograms: [batch_size, mel_bins, time_frames]
                               batch_transcription_ids,  # ASR text tokens (if available) or placeholder text when decoder removed
                               batch_start_positions,    # Where to insert audio in text sequence,  Calculated by _prepare_audio_context_and_start_positions() - tells where <|AUDIO|> tokens are
                               alpha_list: List[float],  # Per-clip transcription scaling factors
                               beta_list: List[float]    # Per-clip continuous audio scaling factors
        ):
        """
        Prepare the embeddings input for the LLM.
        Batch_features: list of audio features
        Batch_transcription_ids: list of transcription ids
        Batch_start_positions: list of start positions
        """

        N_audio = len(batch_start_positions) # Number of audio clips in this batch
        
        # Get list of transcription embeddings
        # Convert ASR transcription text tokens → LLM embeddings
        # If Whisper decoder is removed, these will be placeholder tokens
        transcription_embeddings_list = []
        with torch.no_grad():
            for audio_batch_idx in range(N_audio):
                transcription_embeddings = self.llm_model.model.embed_tokens(
                    batch_transcription_ids[audio_batch_idx].squeeze(0)
                ) # (length, dim)
                transcription_embeddings_list.append(transcription_embeddings)

        # Forward speech encoder and connector
        # Get audio features from Qformer
        # Fixed size output: batch_audio_features shape is [batch_size, prompt_size, llm_hidden_dim] where prompt_size=64 (configurable)
        batch_audio_features, batch_audio_feature_lengths = self.perception(
            input_features=batch_features, transcription_embeddings_list=transcription_embeddings_list
        )

        assert len(batch_start_positions) == len(batch_transcription_ids) == batch_audio_features.size(0) == len(batch_audio_feature_lengths), "batch_start_positions, batch_transcription_ids, audio_features, speech_feature_lengths must have the same length."

        # entire prompt (system message + user question + choices + instructions) gets converted to LLM embeddings
        # [---- Other text embeddings ----][---- placeholder embeddings ----][---- Other text embeddings ----]
        inputs_embeds = self.llm_model.model.embed_tokens(input_ids) # Shape: [batch_size, total_text_length, llm_hidden_dim]
        
        # Replace placeholder embeddings with audio features + transcription embeddings
        for audio_batch_idx in range(N_audio):
            start_position = batch_start_positions[audio_batch_idx] # tuple (text_idx, audio_start_position)
            text_batch_idx = start_position[0] # Which text in the batch\
            audio_start_position = start_position[1] # Position where <|AUDIO|> token was found

            # get the speech features   
            audio_features = batch_audio_features[audio_batch_idx] # [64, llm_dim]
            speech_feature_length = batch_audio_feature_lengths[audio_batch_idx]
            
            # get transcription embeddings
            transcription_embeddings = transcription_embeddings_list[audio_batch_idx] # (length, dim)
            
            ### VAD-driven alpha/beta scaling (per-clip values from policy)
            alpha = float(alpha_list[audio_batch_idx])
            beta = float(beta_list[audio_batch_idx])
            
            # Scale audio features (continuous Q-Former output) by beta
            if beta != 1.0:
                print(f"    🔧 Scaling audio features by beta={beta:.2f}")
                audio_features = audio_features * beta
            
            # Scale transcription embeddings (decoder output) by alpha
            if alpha != 1.0:
                print(f"    🔧 Scaling transcription embeddings by alpha={alpha:.2f}")
                transcription_embeddings = transcription_embeddings * alpha
            
            # OLD CODE (hardcoded values - kept for reference):
            # ### Adding a beta scalling factor to scale the audio feature embeddings
            # # audio_features = audio_features * beta, 0 <= beta <= 1.0
            # beta = 0.0
            # if beta != 1.0:
            #     print(f"    🔧 Scaling audio features by beta={beta}")
            #     audio_features = audio_features * beta
            #
            # #### Adding a alpha blending factor to scale the transcription embeddings
            # # transcription_embeddings = transcription_embeddings * alpha, 0 <= alpha <= 1.0
            # alpha = 1.0
            # if alpha != 1.0:
            #     print(f"    🔧 Scaling transcription embeddings by alpha={alpha}")
            #     transcription_embeddings = transcription_embeddings * alpha

            # # concat the speech features and transcription embeddings
            audio_embeddings = torch.cat([audio_features, transcription_embeddings], dim=0) # Result: [64 + transcription_length, llm_dim]

            assert audio_embeddings.size(0) == (speech_feature_length + transcription_embeddings.size(0))

            # 🔧 Ensure dtype consistency between audio embeddings and text embeddings
            if audio_embeddings.dtype != inputs_embeds.dtype:
                audio_embeddings = audio_embeddings.to(inputs_embeds.dtype)

            # # replace the input_embeds with the audio features
            # # [---- Other text embeddings ----][---- audio features + transcription embeddings ----][---- Other text embeddings ----]
            target_slice = slice(audio_start_position, audio_start_position + audio_embeddings.size(0))
            inputs_embeds[text_batch_idx, target_slice] = audio_embeddings
            


            if input_ids[text_batch_idx, audio_start_position-1] == 128096:
                # for debugging
                logging.warning(input_ids[text_batch_idx, audio_start_position-1: audio_start_position + audio_embeddings.size(0)+1])

            # clean GPU memory
            del audio_features, speech_feature_length, transcription_embeddings, audio_embeddings

        return inputs_embeds # [batch_size, total_seq_len, llm_dim]
        
    def state_dict(self, destination=None, prefix: str = '', keep_vars: bool = False):  # type: ignore[override]
        full = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)  # type: ignore[arg-type]
        trainable = OrderedDict()
        named = dict(self.named_parameters())
        for k, v in full.items():
            base_name = k[len(prefix):] if prefix and k.startswith(prefix) else k
            param = named.get(base_name, None)
            if param is not None and param.requires_grad:
                trainable[k] = v
        return trainable


    def _generate_step(self, inputs, pad_token_id, temperature=0.7, top_p=0.9, max_new_tokens=512, do_sample=True):
        input_ids = inputs["context_input_ids"] # only context inputs
        attention_mask = inputs["context_attention_mask"] # only context attention mask
        batch_start_positions = inputs["context_batch_start_positions"]

        batch_transcription_ids = inputs["batch_transcription_ids"]
        # batch_audio_features, batch_audio_feature_lengths = self.perception()

        # get the generated text
        inputs_embeds = self._prepare_inputs_for_llm(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            batch_features=inputs["batch_features"],
            batch_transcription_ids=batch_transcription_ids, 
            batch_start_positions=batch_start_positions,
            alpha_list=inputs["alpha_list"],
            beta_list=inputs["beta_list"]
        )

        if do_sample is False:
            top_p = None
            temperature = None
        
        generated_ids = self.llm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            pad_token_id=pad_token_id,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample
        )

        return generated_ids


    def configure_trainable_parameters(self):
        """
        for training, log the trainable parameters
        """

        known_parameters = []
        # Freeze LLM parameters
        for name, params in self.llm_model.named_parameters():
            params.requires_grad = False
            known_parameters.append(f"llm_model.{name}")

        # Freeze encoder parameters
        for name, params in self.perception.whisper.named_parameters():
            params.requires_grad = False
            known_parameters.append(f"perception.whisper.{name}")


        # Make other parameters or lora parameters trainable
        self.trainable_parameter_names = []
        trainable_parameters = []
        for name, params in self.named_parameters():
            if name not in known_parameters or "lora" in name:
                params.requires_grad = True
                self.trainable_parameter_names.append(name)
                trainable_parameters.append(params)



    def _setup_generation(self):

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_id, cache_dir=os.getenv("HF_HOME"))
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        
        # Add BOTH special tokens to the tokenizer
        self.tokenizer.add_tokens([self.audio_locator, self.placeholder_token])
        
        # 🔧 CRITICAL: Resize LLM embeddings after adding new tokens to avoid index errors
        self.llm_model.resize_token_embeddings(len(self.tokenizer))
        print(f"✅ Resized LLM embeddings to {len(self.tokenizer)} tokens")
        
        # 🔧 Load processor with proper config - prioritize local if available
        whisper_local = getattr(self.config, "whisper_local_weights", None)
        if whisper_local and os.path.isdir(whisper_local):
            print(f"  🔧 Loading processor from local config: {whisper_local}")
            self.processor = AutoProcessor.from_pretrained(whisper_local, cache_dir=os.getenv("HF_HOME"))
        else:
            print(f"  🔧 Loading processor from HuggingFace: {self.config.encoder_model_id}")
            self.processor = AutoProcessor.from_pretrained(self.config.encoder_model_id, cache_dir=os.getenv("HF_HOME"))

        # 🔧 Sync processor with actual model weights
        self._sync_processor_with_model()

        assert len(self.tokenizer.tokenize(self.audio_locator)) == 1, "audio_locator must be a single token"
        assert len(self.tokenizer.tokenize(self.placeholder_token)) == 1, "placeholder_token must be a single token in the tokenizer"

        # VAD - Robust CPU-only loading with buffer verification
        self.use_vad = getattr(self.config, "use_vad", True)
        if self.use_vad:
            try:
                self.vad_model, utils = self._load_vad_cpu(force_reload=False)
                if self.vad_model is not None:
                    (self.get_speech_timestamps, _, _, _, _) = utils
                    print("    ✅ VAD model loaded with robust CPU configuration")
                    print("    🔧 VAD utils wired: get_speech_timestamps OK")
                else:
                    print("    ⚠️ VAD model loading failed, disabling VAD")
                    self.use_vad = False
            except Exception as e:
                print(f"    ⚠️ VAD model loading failed: {e}")
                print("    Disabling VAD for this session")
                self.use_vad = False
        else:
            print("    ℹ️ VAD disabled - assuming all audio contains speech")
    
    def _load_vad_cpu(self, model_path="silero_vad", force_reload=False):
        """
        Load VAD model ensuring all components are on CPU
        Fixes TorchScript buffer device conflicts with force_reload and buffer verification
        """
        try:
            # Silero VAD ipdb shim - prevents ImportError inside the hub code
            try:
                import ipdb  # noqa: F401
            except Exception:
                import types, sys
                sys.modules['ipdb'] = types.SimpleNamespace(set_trace=lambda *a, **k: None)
            
            # Load VAD model (cache-friendly after initial setup)
            vad_model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model=model_path,
                force_reload=force_reload,  # Cache-friendly now that setup is stable
                verbose=False
            )
            
            # Explicitly move to CPU
            vad_model = vad_model.cpu()
            
            # Verify all buffers and parameters are on CPU
            for name, param in vad_model.named_parameters():
                if param.device.type != 'cpu':
                    param.data = param.data.cpu()
            
            for name, buffer in vad_model.named_buffers():
                if buffer.device.type != 'cpu':
                    buffer.data = buffer.data.cpu()
            
            # Set to eval mode
            vad_model.eval()
            
            return vad_model, utils
            
        except Exception as e:
            print(f"    ❌ Failed to load VAD: {e}")
            return None, None

    def _process_vad_cpu_safe(self, audio_array):
        """
        Robust, CPU-only VAD. Never throws. Returns [] only when confidently no speech.
        """
        try:
            import numpy as np
            import torch

            # ---- Coerce to clean mono float32 ----
            if torch.is_tensor(audio_array):
                audio_np = audio_array.detach().cpu().numpy()
            else:
                audio_np = np.asarray(audio_array)
            audio_np = np.asarray(audio_np, dtype=np.float32).reshape(-1)

            # Remove NaNs/Infs
            if not np.isfinite(audio_np).all():
                audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)

            # Normalize peak to 1.0 if wildly scaled
            peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
            if peak > 0 and peak != 1.0:
                audio_np = audio_np / peak

            # Silero's 30 ms windows at 16k ~ 480 samples; require a few windows
            if audio_np.size < int(0.03 * 16000):
                # Treat as speech so pipeline doesn't wipe it out
                return [{"start": 0, "end": audio_np.size}]

            # ---- Run on CPU float32 ----
            audio_tensor = torch.from_numpy(audio_np).float().cpu()

            with torch.no_grad():
                # Conservative params: reduce false negatives
                speech_ts = self.get_speech_timestamps(
                    audio_tensor,
                    self.vad_model,
                    sampling_rate=16000,
                    threshold=0.5,
                    min_speech_duration_ms=100,
                    min_silence_duration_ms=100,
                    speech_pad_ms=80,
                )

            # If Silero returns nothing but the audio is clearly non-silent, fail open
            if not speech_ts and peak > 1e-4:
                return [{"start": 0, "end": audio_np.size}]

            return speech_ts

        except Exception as e:
            # Special-case Silero's "speech_prob" bug: treat as speech
            msg = str(e)
            if "speech_prob" in msg and "not associated with a value" in msg:
                return [{"start": 0, "end": (len(audio_array) if hasattr(audio_array, '__len__') else 1)}]
            print(f"    ⚠️ VAD processing failed: {e}; returning empty segments")
            return []

    def _sync_processor_with_model(self):
        """Ensure processor feature extractor matches the loaded model"""
        fe = getattr(self.processor, "feature_extractor", None)
        if fe is None:
            return
            
        try:
            # Get actual mel bins from conv1 - single source of truth
            actual_mel_bins = int(self.perception.whisper.model.encoder.conv1.weight.shape[1])
            current_n_mels = getattr(fe, "n_mels", None)
            
            if current_n_mels != actual_mel_bins:
                print(f"    🔧 Updating processor mel bins: {current_n_mels} → {actual_mel_bins}")
                
                # Update all mel-related attributes
                fe.n_mels = actual_mel_bins
                if hasattr(fe, "feature_size"):
                    fe.feature_size = actual_mel_bins
                    
                # Force regeneration of mel_filters with correct dimensions
                # We need to do this explicitly since the local config might have wrong values
                try:
                    from transformers.models.whisper.feature_extraction_whisper import mel_filter_bank
                    import numpy as np
                    import torch
                    
                    # Get parameters from feature extractor
                    n_fft = getattr(fe, "n_fft", 400)
                    sampling_rate = getattr(fe, "sampling_rate", 16000)
                    
                    # Generate new mel filters
                    mel_filters = mel_filter_bank(
                        num_frequency_bins=n_fft // 2 + 1,  # 201 for n_fft=400
                        num_mel_filters=actual_mel_bins,     # 80 for Whisper-Large
                        min_frequency=0.0,
                        max_frequency=8000.0,
                        sampling_rate=sampling_rate,
                        norm="slaney",
                        mel_scale="slaney",
                    )
                    
                    # Convert to numpy array if needed
                    if isinstance(mel_filters, torch.Tensor):
                        mel_filters = mel_filters.numpy()
                    
                    fe.mel_filters = mel_filters
                    print(f"    🔧 Regenerated mel_filters shape: {mel_filters.shape}")
                    
                except Exception as mel_error:
                    print(f"    ⚠️ Mel filter regeneration failed: {mel_error}")
                    # Fallback: set to None and hope for lazy initialization
                    fe.mel_filters = None
                    
                print(f"    ✅ Updated processor: n_mels={fe.n_mels}, feature_size={getattr(fe, 'feature_size', 'N/A')}")
            else:
                print(f"    ✅ Processor n_mels already matches model: {actual_mel_bins}")
                
            # Final verification logs 
            print(f"    🔎 processor.n_mels: {fe.n_mels}")
            mel_filters_shape = getattr(fe.mel_filters, 'shape', None) if hasattr(fe, 'mel_filters') else None
            print(f"    🔎 mel_filters shape: {mel_filters_shape}")
            print(f"    ✅ Final processor n_mels: {fe.n_mels}")
                    
        except Exception as e:
            print(f"    ⚠️ Could not sync processor with model weights: {e}")


    def generate(self, messages,
        # LLM generation args
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        max_new_tokens=512,
        ):
        """
        messages = [
            {
                "role": "system",
                "content": "Focus on the audio clips and instructions.",
            },
            {
                "role": "user",
                "content": "Hello! this is my audio <|AUDIO|>. Help me transcribe."
                "audios": [
                    "audio": "/path/to/filepath", # path to audio file
                    "text": None # Optional, None or provide text
                ]
            },
        ]
        """
        if not hasattr(self, "tokenizer"):
            self._setup_generation()

        if isinstance(messages, list):
            if isinstance(messages[0], dict):
                messages_list = [messages]
            else: 
                messages_list = messages
        else:
            raise ValueError("messages should be a list of dictionaries or a list of lists.")

        all_audios = []
        all_transcriptions = []
        for messages in messages_list:
            for message in messages:
                content = message["content"]
                audios = message.get("audios", [])
                assert len(audios) == content.count(self.audio_locator), "audio count does not match (<|AUDIO|>) count"

                for audio in audios:
                    all_audios.append(audio["audio"])
                    all_transcriptions.append(audio.get("text"))

        if len(all_audios) > 0:
            """
            If audios are provided, run:
            1. get features and transcription
            2. prepare LLM inputs
            3. run generation
            """

            batch_features = []
            asr_features = []
            asr_indices = []
            alpha_list = []  # 🔧 VAD-driven transcription weights
            beta_list = []   # 🔧 VAD-driven continuous audio weights
            
            for i, (audio, trans) in enumerate(zip(all_audios, all_transcriptions)):
                if not os.path.exists(audio):
                    raise ValueError(f"Audio file {audio} does not exist.")

                # Extract audio features
                feature = AudioSegment.from_file(
                    audio,
                    target_sr=16000,
                    channel_selector="average"
                ).samples

                batch_features.append(feature)
                
                # Compute total audio length in samples for speech ratio calculation
                total_len_samples = int(feature.shape[-1]) if hasattr(feature, 'shape') else len(feature)

                # Default: assume full-speech if no VAD
                speech_ts = [{"start": 0, "end": total_len_samples}]
                is_speech = True

                # Run VAD detect if there is speech in the audio (robust CPU-only processing)
                # Only perform VAD and ASR if Whisper decoder is available
                if self._has_whisper_decoder_available():
                    if self.use_vad and hasattr(self, 'vad_model') and hasattr(self, 'get_speech_timestamps'):
                        # Use robust CPU-safe VAD processing (handles all normalization internally)
                        speech_ts = self._process_vad_cpu_safe(feature)
                        is_speech = len(speech_ts) > 0
                    else:
                        # No VAD available - assume full speech
                        is_speech = True
                    
                    if is_speech and trans is None:
                        asr_features.append(feature)
                        asr_indices.append(i)
                    if not is_speech:
                        all_transcriptions[i] = " "
                else:
                    # Whisper decoder removed - skip VAD and use placeholder for missing transcriptions
                    if trans is None:
                        all_transcriptions[i] = "[Audio transcription unavailable - decoder removed]"
                
                # 🔧 Compute alpha/beta: use VAD-driven policy if enabled, otherwise use default values
                if self.config.use_vad_alpha_beta:
                    # VAD-driven adaptive scaling
                    speech_ratio = self._speech_ratio_from_ts(speech_ts, total_len_samples, sr=16000)
                    has_decoder = self._has_whisper_decoder_available()
                    has_transcription = (all_transcriptions[i] is not None) and (all_transcriptions[i].strip() != "")
                    
                    alpha, beta = self._alpha_beta_policy(speech_ratio, has_decoder, has_transcription)
                    
                    # Log the VAD-driven policy decision (optional - can be removed for production)
                    if i < 3:  # Only log first 3 clips to avoid spam
                        print(f"    🔧 [VAD-driven] Clip {i}: speech_ratio={speech_ratio:.2f}, has_decoder={has_decoder}, has_trans={has_transcription} → alpha={alpha:.2f}, beta={beta:.2f}")
                else:
                    # Use default/manual values from config
                    alpha = self.config.default_alpha
                    beta = self.config.default_beta
                    
                    # Log the default values being used
                    if i < 3:  # Only log first 3 clips to avoid spam
                        print(f"    🔧 [Fixed values] Clip {i}: alpha={alpha:.2f}, beta={beta:.2f}")
                
                alpha_list.append(alpha)
                beta_list.append(beta)
            
            batch_features = self.processor(batch_features, sampling_rate=16000, return_tensors="pt").input_features
            batch_features = batch_features.to(self.device)
            
            # 🔧 Ensure audio features match model dtype for consistency
            model_dtype = next(self.perception.whisper.parameters()).dtype
            if batch_features.dtype != model_dtype:
                batch_features = batch_features.to(model_dtype)
            
            audio_size_list = [self.config.prompt_size] * len(batch_features)


            # RUN ASR - Only if Whisper decoder is available
            if asr_features and self._has_whisper_decoder_available():
                asr_features = self.processor(asr_features, sampling_rate=16000, return_tensors="pt").input_features
                asr_features = asr_features.to(self.device)
                
                # 🔧 Ensure ASR features match model dtype
                if asr_features.dtype != model_dtype:
                    asr_features = asr_features.to(model_dtype)

####################################  Changed Whisper Ouput  ######################################################################
                target_language = "hi"  # Change this to your desired language code
                forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=target_language)
                
                transcriptions = self.perception.whisper.generate(
                    input_features=asr_features,
                    attention_mask=None,
                    max_new_tokens=128,
                    # forced_decoder_ids=forced_decoder_ids
                    # language='hi'
                )
                transcriptions = self.processor.batch_decode(
                    transcriptions,
                    skip_special_tokens=True,
                )
            elif asr_features and not self._has_whisper_decoder_available():
                # Whisper decoder removed - use placeholder transcriptions
                print("⚠️ Whisper decoder not available, using placeholder transcriptions for ASR")
                transcriptions = ["[Audio transcription unavailable - decoder removed]"] * len(asr_features)
            else:
                # no audio needs ASR result
                transcriptions = []

            
            for i, transcription in zip(asr_indices, transcriptions):
                all_transcriptions[i] = transcription.strip()
                    
            transcription_size_list = [
                len(self.tokenizer.encode(text, add_special_tokens=False))
                for text in all_transcriptions
            ]


            audio_context_list = []
            start_positions_list = []
            for messages in messages_list:
                audio_context = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

                # <start_audio><|AUDIO|><end_audio> is a indicator used in the training stage
                # We replace <|AUDIO|> with <start_audio><|AUDIO|><end_audio> here
                audio_context = audio_context.replace(self.audio_locator, f"<start_audio>{self.audio_locator}<end_audio>")

                audio_context, start_positions = _prepare_audio_context_and_start_positions(
                        token_list=self.tokenizer.tokenize(audio_context), 
                        audio_locator=self.audio_locator,
                        audio_size_list=audio_size_list,
                        transcription_size_list=transcription_size_list,
                        placeholder_token=self.placeholder_token
                    )


                audio_context = self.tokenizer.convert_tokens_to_string(audio_context)
                audio_context_list.append(audio_context)

                start_positions_list.append(start_positions)


            audio_context_inputs = self.tokenizer(
                audio_context_list,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_length=True,
                add_special_tokens=False,
            )

            # Force mask dtype to long to silence edge-case warnings
            audio_context_inputs['attention_mask'] = audio_context_inputs['attention_mask'].to(dtype=torch.long)

            audio_context_batch_start_positions = []
            for i in range(audio_context_inputs["length"].size(0)):
                total_length = audio_context_inputs["length"][i]
                pad_length = total_length - audio_context_inputs["attention_mask"][i].sum()

                for start_position in start_positions_list[i]:
                    audio_context_batch_start_positions.append((i, start_position + pad_length))

            batch_transcription_ids = []
            for transcription in all_transcriptions:
                batch_transcription_ids.append(
                    self.tokenizer.encode(transcription, add_special_tokens=False, return_tensors="pt").long().to(self.device)
                )

            inputs = {
                "batch_features": batch_features,
                "batch_transcription_ids": batch_transcription_ids,

                "context_input_ids": audio_context_inputs["input_ids"],
                "context_attention_mask": audio_context_inputs['attention_mask'],
                "context_batch_start_positions": audio_context_batch_start_positions,
                
                # 🔧 VAD-driven alpha/beta scaling factors
                "alpha_list": alpha_list,
                "beta_list": beta_list,
            }
            inputs = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }

            generated_ids = self._generate_step(
                inputs, 
                pad_token_id=self.tokenizer.pad_token_id,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample)

            return GenerationOutput(
                text=self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True),
                audios=[(a, t) for a,t in zip(all_audios, all_transcriptions)],
                generated_ids=generated_ids.tolist()
            )

        else:
            """
            if no audios are provided, it's identical to the original LLM generation
            """

            inputs = self.tokenizer.apply_chat_template(
                messages_list,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer(inputs, return_tensors="pt", padding=True).to(self.device)
            inputs["attention_mask"] = inputs["attention_mask"].to(dtype=torch.long)

            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]

            generated_ids = self.llm_model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                eos_token_id=terminators,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample
            )

            generated_ids_list = []
            for i in range(len(generated_ids)):
                generated_ids_list.append(generated_ids[i][inputs["input_ids"].shape[1]:].tolist())

            return GenerationOutput(
                text=self.tokenizer.batch_decode(generated_ids_list, skip_special_tokens=True),
                audios=[],
                generated_ids=generated_ids_list
            )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """
        Custom from_pretrained method to load pretrained LLM and Whisper model.
        model.safetensors only contains trainable parameters from DeSTA2.5-Audio.
        """
        
        cache_dir = kwargs.get("cache_dir", os.getenv("HF_HOME"))

        config = cls.config_class.from_pretrained(pretrained_model_name_or_path, cache_dir=cache_dir)
        model = cls(config)
        
        if os.path.isdir(pretrained_model_name_or_path):
            model.load_state_dict(
                load_file(os.path.join(pretrained_model_name_or_path, "model.safetensors")), strict=False
            )
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=pretrained_model_name_or_path, filename="model.safetensors", cache_dir=cache_dir)
            model.load_state_dict(
                load_file(path), strict=False
            )

        return model