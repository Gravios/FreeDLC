#
# FreeDLC workspace layer
#
"""Groups of videos, for splitting training data per group.

Video ids follow a naming scheme, by default ``<lab>-<experimenter>-<subject>``
(``stanford-jg-ra14``, ``thakorn-wl-ra02-cam1``), and a video's group is one of its
fields, by default the lab: videos from different labs or setups differ the most, and
each should be both trained and tested on. The last field takes the rest of the id
(``ra02-cam1`` above). Ids that do not follow the scheme form the group ``other``.

Both are set in ``project.toml``'s ``[groups]`` table, which can instead name the
groups by patterns of their video ids (:func:`fnmatch.fnmatchcase`: ``*`` any text,
``?`` one character, ``[ab]`` one of)::

    [groups]
    naming = "<lab>-<experimenter>-<subject>"   # the default
    by = "lab"                                  # the default

    [groups]                                    # or: groups by patterns
    stanford = ["stanford-*"]
    track = ["track-*", "*-treadmill-*"]

With patterns, a video belongs to the first group, in the table's order, one of whose
patterns its id matches, and videos matching none form the group ``other``.

Training splits per group (:func:`~.coco_export.split_coco`): each group gives the
same share of its frames to the test set, so every group is tested on. When all videos
fall into one group the split is the one it always was.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = ["DEFAULT_BY", "DEFAULT_NAMING", "OTHER", "Groups", "parse_groups"]

#: the group of videos no pattern matches, or whose id does not follow the naming scheme
OTHER = "other"
#: how video ids are built, by default
DEFAULT_NAMING = "<lab>-<experimenter>-<subject>"
#: the field of the naming scheme that names a video's group, by default
DEFAULT_BY = "lab"
#: keys of [groups] that are settings, not group names
_SETTINGS = ("naming", "by")
_FIELD = re.compile(r"<([A-Za-z_][A-Za-z0-9_]*)>")


def naming_regex(naming: str) -> re.Pattern:
    """The regular expression of a naming scheme: each ``<field>`` the shortest text, the last the rest."""
    fields = _FIELD.findall(naming)
    if not fields:
        raise ValueError(f"[groups] naming {naming!r} names no field: write fields as <name>, like {DEFAULT_NAMING!r}")
    if len(set(fields)) != len(fields):
        raise ValueError(f"[groups] naming {naming!r} names a field twice")
    pattern, last = "", fields[-1]
    pos = 0
    for match in _FIELD.finditer(naming):
        pattern += re.escape(naming[pos:match.start()])
        name = match.group(1)
        pattern += f"(?P<{name}>.+)" if name == last else f"(?P<{name}>.+?)"
        pos = match.end()
    pattern += re.escape(naming[pos:])
    return re.compile(pattern)


@dataclass(frozen=True)
class Groups:
    """How videos fall into groups: by patterns of their ids, else by a field of their naming scheme."""

    patterns: tuple[tuple[str, tuple[str, ...]], ...] = ()
    naming: str = DEFAULT_NAMING
    by: str = DEFAULT_BY

    @property
    def by_patterns(self) -> bool:
        return bool(self.patterns)

    def group_of(self, video_id: str) -> str:
        """The group of ``video_id`` (``other`` when no pattern matches or the id is not named by the scheme)."""
        if self.patterns:
            for name, patterns in self.patterns:
                if any(fnmatchcase(video_id, pattern) for pattern in patterns):
                    return name
            return OTHER
        match = naming_regex(self.naming).fullmatch(video_id)
        return match.group(self.by) if match else OTHER

    def by_video(self, video_ids: Iterable[str]) -> dict[str, str]:
        return {vid: self.group_of(vid) for vid in video_ids}

    def names(self, video_ids: Iterable[str] = ()) -> list[str]:
        """The groups' names: the patterns' in order, else those of ``video_ids``; ``other`` last."""
        if self.patterns:
            return [name for name, _ in self.patterns] + [OTHER]
        found = sorted({self.group_of(vid) for vid in video_ids} - {OTHER})
        return found + [OTHER]

    def describe(self) -> str:
        if self.patterns:
            return "by video id patterns ([groups] in project.toml)"
        return f"by <{self.by}> of the video ids, named {self.naming}"


def parse_groups(table) -> Groups:
    """The ``[groups]`` table, checked; without it the defaults (``<lab>`` of ``<lab>-<experimenter>-<subject>``).

    Raises:
        ValueError: on a group value that is not a pattern or a list of them, an empty
            list, a group named ``other``, a naming scheme without fields, or a ``by``
            that is not one of the scheme's fields.
    """
    if not table:
        return Groups()
    if not isinstance(table, dict):
        raise ValueError(f"[groups] must be a table, got {table!r}")
    naming = table.get("naming", DEFAULT_NAMING)
    by = table.get("by", DEFAULT_BY if "naming" not in table else None)
    if not isinstance(naming, str):
        raise ValueError(f"[groups] naming must be text like {DEFAULT_NAMING!r}, got {naming!r}")
    fields = _FIELD.findall(naming)
    naming_regex(naming)  # checks it
    if by is None:
        by = fields[0]
    if by not in fields:
        raise ValueError(f"[groups] by = {by!r} is not a field of the naming {naming!r} ({', '.join(fields)})")
    out = []
    for name, value in table.items():
        if name in _SETTINGS:
            continue
        if name == OTHER:
            raise ValueError(f"[groups] {OTHER!r} is the group of videos no pattern matches; name the group otherwise")
        patterns = [value] if isinstance(value, str) else value
        if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) and p for p in patterns):
            raise ValueError(f"[groups] {name} must be a video id pattern or a list of them, got {value!r}")
        out.append((str(name), tuple(patterns)))
    return Groups(tuple(out), naming=naming, by=by)
