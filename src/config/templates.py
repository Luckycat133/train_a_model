"""Configuration template generation utilities."""
import logging
from typing import Dict, List, Optional, Tuple
from src.config.schema import ExperimentConfig
from src.config.validator import ConfigValidator

logger = logging.getLogger(__name__)

def load_and_validate_config(
    config_path: str,
    experiment_type: Optional[str] = None,
    strict: bool = True,
) -> Tuple[bool, Optional[ExperimentConfig], Dict[str, List[str]]]:
    """Load and validate a configuration file."""
    validator = ConfigValidator(strict=strict)

    is_valid, config_dict = validator.validate_file(config_path)

    if not is_valid or config_dict is None:
        return False, None, {"general": [f"Failed to load config file: {config_path}"]}

    return validator.validate_complete(config_dict, experiment_type)



def create_config_template(output_path: str, template_type: str = "pretrain") -> bool:
    """Create a configuration template file."""
    from pathlib import Path
    import yaml
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = {"experiment_type": template_type}
    Path(output_path).write_text(yaml.safe_dump(data), encoding="utf-8")
    return True
