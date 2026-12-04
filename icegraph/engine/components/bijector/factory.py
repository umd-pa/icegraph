# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

# local package
from icegraph.engine.components.factory import ComponentFactoryBase

# local subpackage
from .bijector import Bijector

__all__ = ["BijectorFactory"]


class BijectorFactory(ComponentFactoryBase[Bijector]):
    pass


# there is one bijector, its parts are selected in its config
BijectorFactory.register(Bijector)
