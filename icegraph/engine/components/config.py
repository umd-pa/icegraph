# Copyright (c) 2025 University of Maryland and the IceCube Collaboration.
# Developed by Taylor St Jean

from __future__ import annotations

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, create_model, model_validator

from icegraph.common.engine import ComponentKind

import logging
logger = logging.getLogger(__name__)

__all__ = ["component_group", "ComponentConfig"]


class ComponentConfig(BaseModel):
    name:   str
    kwargs: dict[str, Any]


class _ComponentGroup(BaseModel):
    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _warn_on_extra(cls, data):
        if isinstance(data, dict):
            extras = set(data) - set(cls.model_fields)
            if extras:
                logger.warning(
                    "%s ignoring unexpected field(s): %s",
                    cls.__name__,
                    ", ".join(sorted(extras)),
                )
        return data

    def as_mapping(self) -> dict[ComponentKind, ComponentConfig]:
        # an optional component that is not configured is None
        return {ComponentKind(k): v for k, v in dict(self).items() if v is not None}


def component_group(
        *kinds: ComponentKind,
        optional: tuple[ComponentKind, ...] = (),
        name: str
) -> type[_ComponentGroup]:
    """Build a config model with one field per kind. Kinds listed in ``optional`` may be left out."""
    fields: dict[str, Any] = {
        kind.value: (ComponentConfig | None, None) if kind in optional else (ComponentConfig, ...)
        for kind in kinds
    }
    model = create_model(
        name,
        __base__=_ComponentGroup,
        **fields,
    )
    return cast("type[_ComponentGroup]", model)
