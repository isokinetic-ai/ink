"""SQLite query construction. Compare results against Python on hidden fixtures."""
import sqlite3
from .common import Replay, require

TABLES = ["orders", "tickets", "sessions", "shipments", "bookings", "invoices",
          "jobs", "requests", "batches", "deliveries", "reviews", "events"]


def make(case):
    rng = case.rng()
    a, b, c = case.a, case.b, case.c
    table = rng.choice(TABLES)
    path = table + "_report.sql"
    limit = 2 + case.variant % 8
    n, k = rng.randint(3, 23), rng.randint(2, 6)
    schema = ("CREATE TABLE owners(id INTEGER PRIMARY KEY, team TEXT, region TEXT, active INTEGER);\n"
              f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, owner_id INTEGER, amount INTEGER, "
              "units INTEGER, state TEXT, day INTEGER);\n")
    key, key_sql = [
        ("team", "o.team"), ("region", "o.region"), ("owner ID", "o.id"),
        ("state", "t.state"), ("day", "t.day"),
        ("team and state joined by /", "o.team || '/' || t.state"),
        ("region and team joined by /", "o.region || '/' || o.team"),
        (f"zero-based {k}-day bucket (day starts at 0)", f"t.day / {k}")][a]
    metric, agg = [
        ("row count", "COUNT(*)"), ("total units", "SUM(t.units)"),
        ("total amount ignoring NULL, default zero", "COALESCE(SUM(t.amount), 0)"),
        ("count of non-NULL amounts", "COUNT(t.amount)"),
        ("number of distinct days", "COUNT(DISTINCT t.day)"),
        ("maximum units", "MAX(t.units)"),
        ("day span (latest minus earliest)", "MAX(t.day) - MIN(t.day)"),
        ("total amount times units summed per row, NULL amounts count as zero",
         "SUM(COALESCE(t.amount, 0) * t.units)")][b]
    where, cond = [
        ("active owners only (active = 1)", "o.active = 1"),
        (f"days from {n} onward", f"t.day >= {n}"),
        ("exclude cancelled rows", "t.state <> 'cancelled'"),
        (f"at least {k} units", f"t.units >= {k}"),
        (f"amount missing or strictly above {n}", f"(t.amount IS NULL OR t.amount > {n})"),
        ("open or pending states only", "t.state IN ('open', 'pending')"),
        (f"days {n} through {n+12} inclusive", f"t.day BETWEEN {n} AND {n+12}"),
        ("inactive owners or closed rows", "(o.active = 0 OR t.state = 'closed')")][c]
    direction = rng.choice(["ASC", "DESC"])
    sql = (f"SELECT {key_sql} AS label, {agg} AS score\nFROM {table} AS t\n"
           "JOIN owners AS o ON o.id = t.owner_id\n"
           f"WHERE {cond}\nGROUP BY {key_sql}\nORDER BY score {direction}, label ASC\nLIMIT {limit};\n")
    prompt = (f"Use schema.sql to write a single SQLite SELECT in {path}. Join {table}.owner_id to owners.id, "
              f"discard unmatched rows and apply this filter: {where}. Group by {key}. Return label (the group key) "
              f"and score ({metric}). Order by score {direction}, ties by label ASC. Return at most {limit} rows. "
              "Leave the schema intact.")
    t = Replay(case, prompt, {"schema.sql": schema})
    t.call("read_file", path="schema.sql")
    t.call("write_file", path=path, content=sql)
    t.call("read_file", path=path)
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(schema)
        for count in (0, 1, 13, 51, 92):
            db.execute("DELETE FROM owners")
            db.execute(f"DELETE FROM {table}")
            owners = {i: (rng.choice(["A", "B", "C"]), rng.choice(["East", "West", "North"]), i % 2)
                      for i in range(1, 11)}
            db.executemany("INSERT INTO owners VALUES (?,?,?,?)", [(i,*v) for i,v in owners.items()])
            groups = {}
            for i in range(count):
                owner = rng.randrange(1, 13)
                amount = rng.choice([None, 0, n, rng.randint(-10, 90)])
                units, day = rng.randrange(1, 10), rng.randrange(40)
                status = rng.choice(["open", "pending", "closed", "cancelled"])
                db.execute(f"INSERT INTO {table} VALUES (?,?,?,?,?,?)", (i, owner, amount, units, status, day))
                if owner not in owners:
                    continue
                team, region, active = owners[owner]
                if not (active, day >= n, status != "cancelled", units >= k, amount is None or amount > n,
                        status in {"open","pending"}, n <= day <= n+12, not active or status == "closed")[c]:
                    continue
                label = (team,region,owner,status,day,team+"/"+status,region+"/"+team,day//k)[a]
                groups.setdefault(label, []).append((amount,units,day))
            expected = []
            for label, rows in groups.items():
                money, quantities, days = zip(*rows)
                score = (len(rows),sum(quantities),sum(x or 0 for x in money),
                         len(money)-money.count(None),len(set(days)),max(quantities),
                         max(days)-min(days),sum((x or 0)*u for x,u,_ in rows))[b]
                expected.append((label,score))
            expected.sort(key=lambda p: (p[1] if direction == "ASC" else -p[1], p[0]))
            result = db.execute(t.files[path])
            require([d[0] for d in result.description] == ["label", "score"] and
                    result.fetchall() == expected[:limit], case.key)
    finally:
        db.close()
    return t.finish({path: sql}, f"Wrote {path} with the requested grouping, tie-break and {limit}-row limit.", "sql", 5)
