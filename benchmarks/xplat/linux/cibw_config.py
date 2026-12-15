"""Print the cibuildwheel settings of pyproject.toml that apply to one identifier, overrides applied
the way cibuildwheel v4.4.0 applies them (later matching overrides win; a list or table option of an
override replaces the base value unless inherit.<option> says "append" or "prepend").

    python cibw_config.py <pyproject.toml> <identifier> <option>
    option: test-command (one command per line, " && " items split), test-requires (one per line),
            environment / test-environment (VAR=value per line), build, skip.
"""
import fnmatch
import sys
import tomllib


def matches(selector, ident):
    sels = selector if isinstance(selector, list) else selector.split()
    return any(fnmatch.fnmatch(ident, s) for s in sels)


def resolve(cfg, ident, option):
    value = cfg.get(option)
    linux = cfg.get("linux", {})
    if option in linux:
        value = linux[option]
    for ov in cfg.get("overrides", []):
        if not matches(ov["select"], ident) or option not in ov:
            continue
        mode = ov.get("inherit", {}).get(option, "none")
        new = ov[option]
        if mode == "none" or value is None:
            value = new
        elif isinstance(new, dict):
            value = {**value, **new} if mode == "append" else {**new, **value}
        else:
            a = value if isinstance(value, list) else [value]
            b = new if isinstance(new, list) else [new]
            value = a + b if mode == "append" else b + a
    return value


def main():
    path, ident, option = sys.argv[1:4]
    with open(path, "rb") as f:
        cfg = tomllib.load(f)["tool"]["cibuildwheel"]
    value = resolve(cfg, ident, option)
    if value is None:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            print(f"{k}={v}")
    elif isinstance(value, list):
        for v in value:
            print(v)
    else:
        print(value)


if __name__ == "__main__":
    main()
