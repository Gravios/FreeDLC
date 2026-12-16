#
# FreeDLC workspace layer
#
"""Groups of videos, named by video id patterns in ``project.toml``.

A project with videos of different kinds of animals, setups or cohorts names them in a
``[groups]`` table, each group a list of patterns its video ids match
(:func:`fnmatch.fnmatchcase`: ``*`` any text, ``?`` one character, ``[ab]`` one of)::

    [groups]
    white = ["thakorn-wl-*"]
    brown = ["thakorn-br-*", "pilot-br-*"]

A video belongs to the first group, in the table's order, one of whose patterns its id
matches; videos matching none form the group ``other``. Training splits per group
(:func:`~.coco_export.split_coco`): each group gives its share of test frames, so a
small group is tested on too instead of being left to chance. Without the table there
is one group and the split is the one it always was.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = ["OTHER", "Groups", "parse_groups"]

#: the group of videos no pattern matches
OTHER = "other"


@dataclass(frozen=True)
class Groups:
    """Named lists of video id patterns, in the order ``project.toml`` gives them."""

    patterns: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.patterns)

    @property
    def names(self) -> list[str]:
        """The groups' names, ``other`` last."""
        return [name for name, _ in self.patterns] + [OTHER]

    def group_of(self, video_id: str) -> str:
        """The group of ``video_id``: the first whose pattern it matches, else ``other``."""
        for name, patterns in self.patterns:
            if any(fnmatchcase(video_id, pattern) for pattern in patterns):
                return name
        return OTHER

    def by_video(self, video_ids: Iterable[str]) -> dict[str, str]:
        return {vid: self.group_of(vid) for vid in video_ids}


def parse_groups(table) -> Groups:
    """The ``[groups]`` table, checked: group name -> a pattern or a list of patterns.

    Raises:
        ValueError: on a value that is not a pattern or a list of them, an empty list, or
            a group named ``other`` (the name of the videos no pattern matches).
    """
    if not table:
        return Groups()
    if not isinstance(table, dict):
        raise ValueError(f"[groups] must be a table of group = [patterns], got {table!r}")
    out = []
    for name, value in table.items():
        if name == OTHER:
            raise ValueError(f"[groups] {OTHER!r} is the group of videos no pattern matches; name the group otherwise")
        patterns = [value] if isinstance(value, str) else value
        if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) and p for p in patterns):
            raise ValueError(f"[groups] {name} must be a video id pattern or a list of them, got {value!r}")
        out.append((str(name), tuple(patterns)))
    return Groups(tuple(out))
