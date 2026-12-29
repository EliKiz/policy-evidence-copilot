"""Roles that may see a passage, kept next to its vector. A passage without roles is for everyone."""

import re

EVERYONE = "everyone"
ROLE = re.compile(r"[a-z][a-z0-9-]{0,39}")


def allowed_roles(passage):
    """Return the roles of a passage. Unclear roles stop the start instead of opening a document."""
    # A misspelled field name would otherwise open the passage to everyone.
    if any("role" in str(field).lower() and field != "allowed_roles" for field in passage):
        raise ValueError(f"The field for roles is allowed_roles, check {passage['id']}")
    if "allowed_roles" not in passage:
        return (EVERYONE,)
    roles = passage["allowed_roles"]
    if (not isinstance(roles, list) or not roles or EVERYONE in roles
            or any(not isinstance(role, str) or not ROLE.fullmatch(role) for role in roles)):
        raise ValueError(f"List role names such as \"branch-manager\" in allowed_roles for {passage['id']}")
    return tuple(roles)


def visible(roles, role):
    """Tell whether a caller sees a passage with these roles. A caller without a role passes None."""
    return EVERYONE in roles or role in roles
