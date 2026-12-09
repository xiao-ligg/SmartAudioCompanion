"""角色卡、情境脚本、策略定义的加载与校验（YAML）。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from .schemas import STRATEGY_NAMES, RoleCard, Scenario, StrategyDef

T = TypeVar("T", bound=BaseModel)


class CatalogError(ValueError):
    pass


def _load_yaml(path: Path):
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parse(model: type[T], data, path: Path) -> T:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        raise CatalogError(f"{path} 校验失败：\n{e}") from e


class Catalog:
    """data/ 目录下的全部配置。"""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.custom_scenarios: Optional[Callable[[], dict[str, Scenario]]] = None
        self.reload()

    def reload(self) -> None:
        self.strategies: dict[str, StrategyDef] = {}
        for item in _load_yaml(self.data_dir / "strategies.yaml") or []:
            s = _parse(StrategyDef, item, self.data_dir / "strategies.yaml")
            self.strategies[s.id] = s
        missing = set(STRATEGY_NAMES) - set(self.strategies)
        if missing:
            raise CatalogError(f"strategies.yaml 缺少策略定义：{sorted(missing)}")

        self.roles: dict[str, RoleCard] = {}
        for path in sorted((self.data_dir / "roles").glob("*.yaml")):
            role = _parse(RoleCard, _load_yaml(path), path)
            if role.id in self.roles:
                raise CatalogError(f"角色 id 重复：{role.id}（{path}）")
            self.roles[role.id] = role

        self._scenarios: dict[str, Scenario] = {}
        for path in sorted((self.data_dir / "scenarios").glob("*.yaml")):
            sc = _parse(Scenario, _load_yaml(path), path)
            if sc.id in self._scenarios:
                raise CatalogError(f"情境 id 重复：{sc.id}（{path}）")
            self._scenarios[sc.id] = sc

    @property
    def scenarios(self) -> dict[str, Scenario]:
        return self._scenarios | self.custom_scenarios() if self.custom_scenarios else self._scenarios


    def role(self, role_id: str) -> RoleCard:
        try:
            return self.roles[role_id]
        except KeyError:
            raise CatalogError(f"未知角色：{role_id}") from None

    def scenario(self, scenario_id: str) -> Scenario:
        try:
            return self.scenarios[scenario_id]
        except KeyError:
            raise CatalogError(f"未知情境：{scenario_id}") from None

    def strategy(self, name: str) -> StrategyDef:
        return self.strategies[name]
