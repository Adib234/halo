"""Write a copy of a training YAML with its list- and dict-valued fields replaced, which CLI overrides cannot set.

Usage: python render_config.py <recipe.yaml> <out.yaml> <server_url> <group_port> <dataset> <database_root>
"""

import sys

import yaml


def main() -> None:
    recipe, out, server_url, group_port, dataset, database_root = sys.argv[1:]
    with open(recipe) as f:
        config = yaml.safe_load(f)
    config["rollout_server_configs"] = [{"url": server_url, "group_port": int(group_port)}]
    config["dataset"] = [dataset]
    config["environment_kwargs"]["database_root"] = database_root
    with open(out, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


if __name__ == "__main__":
    main()
