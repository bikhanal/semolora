SHARED_EXPERT_PROMPT = """
Provide a detailed visual description of the subject, setting, and content. Do not offer aesthetic judgment or critique.
"""

COMPOSITION_EXPERT_PROMPT = """
Act as a strict structural composition judge. Evaluate the visual geometry of this image. Focus exclusively on framing, rule of thirds, leading lines, and perspective. Do not mention color or light.
"""

LIGHTING_EXPERT_PROMPT = """
You are a master gaffer and colorist. Break down the illumination in this scene. Detail the exposure, contrast, color grading, and white balance. Ignore what the subject is doing.
"""

TECHNICAL_EXPERT_PROMPT = """
Perform a camera technical analysis. I need a review of the focal sharpness, ISO noise levels, likely lens distortion, and shutter speed artifacts. Limit your response to hardware and physics.
"""

COMBINED_EXPERT_PROMPT = """
Provide a comprehensive critique of this photograph, covering composition, lighting, and technical aspects.
"""
