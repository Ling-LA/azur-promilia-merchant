"""Read the comma-separated item selections used in policy and CLI options."""


def split_names(value):
    return list(dict.fromkeys(
        name.strip() for name in value.replace("，", ",").split(",") if name.strip()
    ))
