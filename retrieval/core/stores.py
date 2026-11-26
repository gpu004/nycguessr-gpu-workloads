from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath

import modal


@dataclass(frozen=True)
class Store:
    name: str
    mount: str
    writable: bool = True

    @property
    def root(self) -> Path:
        return Path(self.mount)

    def __truediv__(self, relative: str | Path) -> Path:
        return self.root / relative

    def run(self, run_id: str) -> Path:
        if not run_id.replace("-", "").isalnum():
            raise ValueError("Use an alphanumeric run ID, optionally hyphenated")
        return self.root / run_id

    @property
    def volume(self) -> modal.Volume:
        return self.handle()

    def handle(self, environment: str | None = None, *, create: bool | None = None) -> modal.Volume:
        return _volume(self.name, self.writable if create is None else create, environment)


@cache
def _volume(name: str, create: bool, environment: str | None) -> modal.Volume:
    return modal.Volume.from_name(name, create_if_missing=create, environment_name=environment)


INPUTS = Store("nycguessr", "/inputs", writable=False)
STAGING = Store("nycguessr", "/vol")
GPS_RESULTS = Store("nycguessr-experiment2", "/results")
FUSION_RESULTS = Store("nycguessr-experiment3", "/results")
GEOCELL_RESULTS = Store("nycguessr-experiment4", "/results")
XFEAT = Store("nycguessr-experiment7", "/xfeat", writable=False)
EMBEDDINGS = Store("nycguessr-experiment8", "/results")
PLACE = Store("nycguessr-experiment8", "/place", writable=False)
RESULTS = Store("nycguessr-experiment9", "/results")
BACKBONE = Store("nycguessr-backbone-adaptation", "/backbone")
MULTIVIEW = Store("nycguessr-multiview-geography", "/multiview")
GRAPH = Store("nycguessr-neighborhood-graph", "/graph-runs")
GEOV4 = Store("nycguessr-geov4", "/geov4")
FASTLAB = Store("nycguessr-fastlab", "/fastlab")

STORES = (
    INPUTS,
    STAGING,
    GPS_RESULTS,
    FUSION_RESULTS,
    GEOCELL_RESULTS,
    XFEAT,
    EMBEDDINGS,
    PLACE,
    RESULTS,
    BACKBONE,
    MULTIVIEW,
    GRAPH,
    GEOV4,
    FASTLAB,
)
SHARED_MOUNTS = {"/results": {GPS_RESULTS, FUSION_RESULTS, GEOCELL_RESULTS, EMBEDDINGS, RESULTS}}

Mounts = dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount]


def volumes(
    *, read: Iterable[Store] = (), write: Iterable[Store] = (), environment: str | None = None
) -> Mounts:
    result: Mounts = {}
    for store, writing in [*((s, False) for s in read), *((s, True) for s in write)]:
        if writing and not store.writable:
            raise ValueError(f"{store.name} at {store.mount} is read-only")
        if store.mount in result:
            raise ValueError(f"Two stores mount at {store.mount}")
        volume = _volume(store.name, writing, environment)
        result[store.mount] = volume if writing else volume.with_mount_options(read_only=True)
    return result


def registered(name: str, mount: str | None = None) -> Store:
    matches = [store for store in STORES if store.name == name and mount in (None, store.mount)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        mounts = ", ".join(store.mount for store in matches)
        raise ValueError(f"Volume {name} mounts at multiple paths ({mounts}); specify mount")
    where = f" at {mount}" if mount else ""
    raise ValueError(f"No store mounts {name}{where}; add it to retrieval.core.stores")
