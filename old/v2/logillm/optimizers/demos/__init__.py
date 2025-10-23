from .bootstrapped_demo_selector import BootstrappedDemoSelector
from .demo_selector import DemoSelector

# Aliases for backward compatibility
DemoCurator = DemoSelector
BootstrappedDemoCurator = BootstrappedDemoSelector

__all__ = [
    "DemoSelector",
    "BootstrappedDemoSelector",
    # Aliases
    "DemoCurator",
    "BootstrappedDemoCurator",
]
