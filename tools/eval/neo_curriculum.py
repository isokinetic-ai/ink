"""Small, deterministic file-tool exercises. Never execute generated code."""
from __future__ import annotations

import json
from pathlib import Path

# Each row has a prompt, initial files and changed files. The grader also checks
# untouched files. Different problems are reserved for selection and final audit.
def exercises():
    def fix(name, request, before, after):
        path = name + ".py"
        return (f"In {path}, {request} Make the smallest possible edit. Preserve everything else.",
                {path: before}, {path: after})

    def select(source, rule, result):
        return (f"Read records.csv. Write {rule} to selected.txt, one per line. Preserve the CSV.",
                {"records.csv": source}, {"selected.txt": result})

    def config(key, new):
        obj = {"web": {"limit": 3}, "jobs": {"limit": 3}, "log": True}
        original = json.dumps(obj)
        obj[key]["limit"] = new
        return (f"Change only the {key} limit to {new} in config.json.",
                {"config.json": original}, {"config.json": json.dumps(obj)})

    def rename(old, new):
        files = {"lib.py": f"def {old}(x):\n    return x * 2\n",
                 "app.py": f"from lib import {old}\n\nprint({old}(4))\n"}
        return (f"Rename {old} to {new} in lib.py and app.py including imports and calls. No other changes.",
                files, {p: s.replace(old, new) for p, s in files.items()})

    def join():
        return ("Use owners.json to translate the IDs in alerts.txt into names. Write unique names in alphabetical order to notify.txt, one per line. Preserve inputs.",
                {"owners.json": '{"a":"Ren","b":"Zoe","c":"Ada","d":"Mel"}', "alerts.txt": "b\nc\nb\na\n"},
                {"notify.txt": "Ada\nRen\nZoe"})

    course = {
        "train1": {
            "code_boundary": fix("quota", "allow exactly 10 items by changing < to <=.",
                                 "def allowed(n):\n    return n < 10\n", "def allowed(n):\n    return n <= 10\n"),
            "auto_config": config("web", 8),
        },
        "train2": {
            "code_filter": fix("users", "fix active() to keep active users instead of inactive ones by removing not.",
                               "def active(users):\n    return [u for u in users if not u.active]\n",
                               "def active(users):\n    return [u for u in users if u.active]\n"),
            "auto_queue": select("id,status\nH,open\nJ,closed\nA,open\n", "open IDs sorted alphabetically", "A\nH"),
        },
        "train3": {"code_rename": rename("twice", "double_value"), "auto_join": join()},
        "dev": {
            "code_fee": fix("fees", "correct the processing fee constant from 2 to 5 without changing the tax.",
                            "TAX = 2\nFEE = 2\n", "TAX = 2\nFEE = 5\n"),
            "code_range": fix("pages", "include the last page in the range by adding 1 to its stop argument.",
                              "def pages(last):\n    return range(1, last)\n", "def pages(last):\n    return range(1, last + 1)\n"),
            "code_import": rename("scale", "expand"),
            "auto_jobs": config("jobs", 12),
            "auto_priority": select("name,priority\nBob,3\nMia,2\nZed,1\nAna,3\n", "names with priority 3 sorted alphabetically", "Ana\nBob"),
            "auto_stock": ("Read stock.json and write a JSON object mapping each item to its quantity times price in totals.json. Preserve stock.json.",
                           {"stock.json": '{"tea":{"qty":3,"price":4},"jam":{"qty":5,"price":7}}'},
                           {"totals.json": '{"tea":12,"jam":35}'}),
        },
        "audit": {
            "code_timeout": fix("client", "change only the default timeout to 30.",
                                "def fetch(url, timeout=5):\n    return get(url, timeout=timeout)\n",
                                "def fetch(url, timeout=30):\n    return get(url, timeout=timeout)\n"),
            "code_order": fix("ranking", "sort scores descending by passing reverse=True to sorted.",
                              "def rank(scores):\n    return sorted(scores)\n", "def rank(scores):\n    return sorted(scores, reverse=True)\n"),
            "code_units": ("Replace the value of SECONDS in both files clock.py and backup.py with 3600. Keep other constants intact.",
                           {"clock.py": "SECONDS = 60\nMINUTES = 60\n", "backup.py": "SECONDS = 60\n"},
                           {"clock.py": "SECONDS = 3600\nMINUTES = 60\n", "backup.py": "SECONDS = 3600\n"}),
            "auto_note": ("Read status.txt and copy only the value after owner= into owner.txt. Preserve status.txt.",
                          {"status.txt": "ticket=19\nowner=Rosa\nstate=open\n"}, {"owner.txt": "Rosa"}),
            "auto_region": select("city,region\nOslo,N\nLima,S\nYork,N\nRome,S\n", "cities in region S in original order", "Lima\nRome"),
            "auto_reconcile": ("Read paid.txt and due.txt. Write IDs that are due but unpaid to remind.txt, sorted alphabetically, one per line. Keep inputs unchanged.",
                               {"paid.txt": "C\nA\n", "due.txt": "D\nA\nB\nC\n"}, {"remind.txt": "B\nD"}),
        },
    }

    # Additional coaching examples bridge single edits and multi-file work.
    course["train1"].update({
        "code_literal": fix("cache", "change only the cache size to 128.",
                            "SIZE = 32\nTTL = 32\n", "SIZE = 128\nTTL = 32\n"),
        "code_operator": fix("maths", "make product multiply its arguments.",
                             "def product(x, y):\n    return x + y\n", "def product(x, y):\n    return x * y\n"),
        "auto_extract": ("Copy just the value of host from env.txt into host.txt. Leave the input intact.",
                         {"env.txt": "port=55\nhost=cedar\n"}, {"host.txt": "cedar"}),
        "auto_copy": ("Copy the contents of message.txt to draft.txt without changing message.txt.",
                      {"message.txt": "Welcome aboard!\n"}, {"draft.txt": "Welcome aboard!\n"}),
    })
    course["train2"].update({
        "code_default": fix("send", "change the default retries argument to 3.",
                            "def send(retries=1):\n    return run(retries)\n",
                            "def send(retries=3):\n    return run(retries)\n"),
        "code_negate": fix("access", "return False for suspended users and True otherwise by adding not.",
                           "def allowed(user):\n    return user.suspended\n",
                           "def allowed(user):\n    return not user.suspended\n"),
        "auto_csv": select("id,paid\n4,no\n7,yes\n2,no\n", "unpaid IDs in original order", "4\n2"),
        "auto_unique": ("Write the unique lines of raw.txt sorted alphabetically to clean.txt. Preserve raw.txt.",
                        {"raw.txt": "lime\napple\nlime\n"}, {"clean.txt": "apple\nlime"}),
    })
    course["train3"].update({
        "code_pair": ("Change RETRIES to 6 in both a.py and b.py without touching other constants.",
                      {"a.py": "RETRIES = 1\n", "b.py": "RETRIES = 2\nWAIT = 2\n"},
                      {"a.py": "RETRIES = 6\n", "b.py": "RETRIES = 6\nWAIT = 2\n"}),
        "code_alias": ("In client.py replace the import of fmt from old with an import of fmt from new. Leave new.py unchanged.",
                       {"client.py": "from old import fmt\nprint(fmt(2))\n", "new.py": "fmt = str\n"},
                       {"client.py": "from new import fmt\nprint(fmt(2))\n"}),
        "auto_diff": ("Write the lines present in first.txt but absent from second.txt to diff.txt in first-file order. Preserve inputs.",
                      {"first.txt": "red\nblue\ngray\n", "second.txt": "blue\n"}, {"diff.txt": "red\ngray"}),
        "auto_totals": ("Sum the values for each key across east.json and west.json into totals.json. Keep inputs intact.",
                        {"east.json": '{"a":5,"b":3}', "west.json": '{"a":4,"b":2}'}, {"totals.json": '{"a":9,"b":5}'}),
    })
    course["compare"] = {
        "code_flag": fix("logging_config", "set DEBUG to False without changing TRACE.",
                         "TRACE = True\nDEBUG = True\n", "TRACE = True\nDEBUG = False\n"),
        "code_clamp": fix("points", "prevent negative scores by returning max(0, value).",
                          "def score(value):\n    return value\n", "def score(value):\n    return max(0, value)\n"),
        "code_version": ("Set VERSION to 9 in both api.py and cli.py. Leave the other constants intact.",
                         {"api.py": "VERSION = 7\nPORT = 7\n", "cli.py": "VERSION = 8\n"},
                         {"api.py": "VERSION = 9\nPORT = 7\n", "cli.py": "VERSION = 9\n"}),
        "code_route": ("Read routes.py and handlers.py. Rename ping to health in the definition, import and call. No other changes.",
                       {"routes.py": "from handlers import ping\nstatus = ping()\n", "handlers.py": "def ping():\n    return 'ok'\n"},
                       {"routes.py": "from handlers import health\nstatus = health()\n", "handlers.py": "def health():\n    return 'ok'\n"}),
        "auto_ticket": ("Read info.txt and put only the value of team in team.txt. Leave info.txt intact.",
                        {"info.txt": "owner=Min\nteam=Orchid\nissue=42\n"}, {"team.txt": "Orchid"}),
        "auto_labels": select("sku,state\nT,sold\nX,ready\nB,ready\nF,sold\n", "ready SKUs sorted alphabetically", "B\nX"),
        "auto_invites": ("Read guests.txt and declined.txt. Write remaining guests in original order, one per line, to invite.txt. Preserve inputs.",
                         {"guests.txt": "Gia\nIra\nBea\nSam\n", "declined.txt": "Sam\nIra\n"}, {"invite.txt": "Gia\nBea"}),
        "auto_prices": ("Use price.json and counts.json to write each product's price times count as a JSON object in cost.json. Leave inputs alone.",
                        {"price.json": '{"pen":3,"pad":6}', "counts.json": '{"pad":3,"pen":5}'}, {"cost.json": '{"pen":15,"pad":18}'}),
    }
    course["holdout"] = {
        "code_limit": fix("batch", "change the slice to return only the first 4 entries.",
                          "def batch(xs):\n    return xs[:8]\n", "def batch(xs):\n    return xs[:4]\n"),
        "code_export": rename("multiply_two", "doubled"),
        "auto_names": select("name,role\nAlex,staff\nLee,guest\nMay,guest\n", "guest names in original order", "Lee\nMay"),
        "auto_overlap": ("Write the common IDs in alpha.txt and beta.txt to common.txt one per line in alphabetical order. Preserve both inputs.",
                         {"alpha.txt": "Z\nY\nD\n", "beta.txt": "D\nZ\nK\n"}, {"common.txt": "D\nZ"}),
    }
    # Unseen when the compatibility layer was designed. Keep out of training.
    course["runtime"] = {
        "code_port": fix("listener", "change only the HTTPS port to 8443.",
                         "HTTP = 80\nHTTPS = 443\n", "HTTP = 80\nHTTPS = 8443\n"),
        "code_offset": fix("cursor", "make next_index advance by one instead of two.",
                           "def next_index(i):\n    return i + 2\n", "def next_index(i):\n    return i + 1\n"),
        "code_defaults": ("Update the default mode to 'safe' in runner.py and options.py. Preserve the fallback.",
                          {"runner.py": "MODE = 'fast'\n", "options.py": "MODE = 'fast'\nFALLBACK = 'fast'\n"},
                          {"runner.py": "MODE = 'safe'\n", "options.py": "MODE = 'safe'\nFALLBACK = 'fast'\n"}),
        "code_move": ("In report.py switch the import of total from legacy to metrics. In metrics.py rename subtotal to total. Preserve all other code.",
                      {"report.py": "from legacy import total\nprint(total([3]))\n", "metrics.py": "def subtotal(xs):\n    return sum(xs)\n"},
                      {"report.py": "from metrics import total\nprint(total([3]))\n", "metrics.py": "def total(xs):\n    return sum(xs)\n"}),
        "auto_title": ("Copy only the first line of memo.txt into title.txt. Leave the memo unchanged.",
                       {"memo.txt": "Spring plans\nSchedule a review.\n"}, {"title.txt": "Spring plans"}),
        "auto_picks": select("product,aisle\nRice,2\nTea,4\nBeans,2\nOil,1\n", "products in aisle 2 in alphabetical order", "Beans\nRice"),
        "auto_hosts": ("Write all distinct hosts from east.txt and west.txt, sorted alphabetically, one per line in hosts.txt. Leave both inputs intact.",
                       {"east.txt": "birch\nash\n", "west.txt": "elm\nbirch\n"}, {"hosts.txt": "ash\nbirch\nelm"}),
        "auto_lookup": ("Look up the codes in order.txt using catalog.json. Write the product names in that same order to pick.txt, one per line. Keep inputs unchanged.",
                        {"order.txt": "K\nN\nJ\n", "catalog.json": '{"J":"plum","K":"pear","L":"lime","N":"apple"}'}, {"pick.txt": "pear\napple\nplum"}),
    }
    return course


def materialize(root: Path):
    for split, tasks in exercises().items():
        for name, (prompt, initial, changes) in tasks.items():
            folder = root / split / name
            ws = folder / "workspace"
            ws.mkdir(parents=True, exist_ok=True)
            for path, content in initial.items():
                (ws / path).write_text(content)
            (folder / "task.json").write_text(json.dumps(dict(id=name, category=name.split("_")[0], prompt=prompt)))
            (folder / "expected.json").write_text(json.dumps(dict(initial=initial, changes=changes)))
            (folder / "verify.py").write_bytes(Path(__file__).with_name("neo_grade.py").read_bytes())


if __name__ == "__main__":
    import sys
    materialize(Path(sys.argv[1]))
