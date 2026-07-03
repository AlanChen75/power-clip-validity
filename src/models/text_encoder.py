"""
models/text_encoder.py - CLIP Text Encoder Wrapper
Power-CLIP / CSS Measurement Paper

Implements:
- Frozen CLIP ViT-B/32 text encoder
- Deterministic prompt generation
- Prompt template handling for E2b robustness test
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional
import open_clip


class CLIPTextEncoder(nn.Module):
    """
    Frozen CLIP Text Encoder
    
    Uses open_clip ViT-B/32 pretrained on OpenAI CLIP.
    All weights are frozen - we only use it to encode text prompts.
    """
    
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cuda",
    ):
        super().__init__()
        
        self.device = device
        
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        
        # Move to device FIRST
        self.clip_model = self.clip_model.to(device)
        
        # Freeze all parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        self.clip_model.eval()
        self.output_dim = self.clip_model.text_projection.shape[1]
        
        # Cache for encoded prompts
        self._prompt_cache = {}
    
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        Encode a list of text prompts
        
        Args:
            texts: List of text strings
        
        Returns:
            Text embeddings (N, embed_dim)
        """
        # Tokenize
        tokens = self.tokenizer(texts).to(self.device)
        
        # Encode
        with torch.no_grad():
            text_features = self.clip_model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def get_attribute_embeddings(
        self,
        attributes: List[str],
        template: str = "A power window whose operational attributes are: {attrs}.",
    ) -> torch.Tensor:
        """
        Get embeddings for attribute sets
        
        Args:
            attributes: List of attribute names
            template: Prompt template with {attrs} placeholder
        
        Returns:
            Embedding (embed_dim,)
        """
        # Sort attributes for deterministic ordering
        sorted_attrs = sorted(attributes)
        attrs_str = ", ".join(sorted_attrs)
        
        prompt = template.format(attrs=attrs_str)
        
        # Check cache
        cache_key = prompt
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]
        
        # Encode
        embedding = self.encode_text([prompt])[0]
        
        self._prompt_cache[cache_key] = embedding
        
        return embedding
    
    def get_all_attribute_embeddings(
        self,
        attribute_sets: List[List[str]],
        template: str = "A power window whose operational attributes are: {attrs}.",
    ) -> torch.Tensor:
        """
        Get embeddings for multiple attribute sets
        
        Args:
            attribute_sets: List of attribute lists
            template: Prompt template
        
        Returns:
            Embeddings (N, embed_dim)
        """
        prompts = []
        for attrs in attribute_sets:
            sorted_attrs = sorted(attrs)
            attrs_str = ", ".join(sorted_attrs)
            prompt = template.format(attrs=attrs_str)
            prompts.append(prompt)
        
        return self.encode_text(prompts)
    
    def clear_cache(self):
        """Clear the prompt cache"""
        self._prompt_cache.clear()
    
    def to(self, device):
        """Move model to device"""
        self.clip_model = self.clip_model.to(device)
        self.device = device
        return self


class PromptGenerator:
    """
    Deterministic prompt generator for attribute sets
    
    Supports multiple templates for E2b robustness testing.
    """
    
    TEMPLATES = {
        'A': "A power window whose operational attributes are: {attrs}.",
        'B': "This electrical load window exhibits the following operational attributes: {attrs}.",
        'C': "Operational attributes present in this power window: {attrs}.",
    }
    
    def __init__(self, template_id: str = 'A'):
        if template_id not in self.TEMPLATES:
            raise ValueError(f"Unknown template: {template_id}. Choose from {list(self.TEMPLATES.keys())}")
        
        self.template_id = template_id
        self.template = self.TEMPLATES[template_id]
    
    def generate(self, attributes: List[str]) -> str:
        """Generate prompt for an attribute set"""
        # Alphabetical ordering for determinism
        sorted_attrs = sorted(attributes)
        attrs_str = ", ".join(sorted_attrs)
        return self.template.format(attrs=attrs_str)
    
    def generate_batch(self, attribute_sets: List[List[str]]) -> List[str]:
        """Generate prompts for multiple attribute sets"""
        return [self.generate(attrs) for attrs in attribute_sets]


def create_text_encoder(config, device: str = "cuda") -> CLIPTextEncoder:
    """Factory function to create text encoder"""
    return CLIPTextEncoder(
        model_name=config.model.text_encoder_name,
        pretrained=config.model.text_encoder_pretrained,
        device=device,
    )
