from collections import defaultdict
from functools import cache

from aocd.models import Puzzle

YEAR = 2026
DAY = 7

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, wanted_id="SHOVEL"):
    locations = dict()
    diff = dict()
    between = dict()
    ids = set()
    for line in data.splitlines():
        if line == "NBG is between GWSP and NGNWH":
            continue
        if line == "X is between GWSP and NGNWH":
            continue
        if "is at" in line:
            loc, _, _, coords = line.split(" ")
            x, y = map(int, coords.split(","))
            locations[loc] = x + y *1j
            ids.add(loc)
        elif "from" in line:
            to_, _, coords, _, from_ = line.split(" ")
            dx, dy = coords.split(",")
            d = (-1 if dx[0] == "-" else 1 ) * int(dx[1:]) + (-1 if dy[0] == "-" else 1 ) * 1j * int(dy[1:])
            diff[to_] = from_, -d
            #diff[from_] = to_, d
            ids.add(to_)
            ids.add(from_)
        elif "between" in line:
            mid, _, _, A, _, B = line.split(" ")
            between[mid] = A, B
            ids.add(mid)
            ids.add(A)
            ids.add(B)
        else:
            print("!!!!!!")
            exit()

    while True:
        prev = set(locations)
        for from_, (to_, d) in diff.items():
            if from_ not in locations and to_ in locations:
                locations[from_] = locations[to_] - d
            if to_ not in locations and from_ in locations:
                locations[to_] = locations[from_] - d  # sign?
        for mid, (A, B) in between.items():
            if A in locations and B in locations:
                locations[mid] = (locations[A] + locations[B]) / 2
                continue
            if mid in locations and B in locations:
                d = locations[mid] - locations[B]
                locations[A] = locations[mid] + d
                continue
            if mid in locations and A in locations:
                d = locations[mid] - locations[A]
                locations[B] = locations[mid] + d
                continue
        if set(locations) == prev:
            #...fail
            break

    tmp = defaultdict(set)
    for mid, (from_, to_) in between.items():
        from_, to_ = sorted((from_, to_))
        tmp[(from_, to_)].add(mid)

    aliases = dict()
    for tt in tmp.values():
        if len(tt) == 2:
            tt = list(tt)
            if tt[0] in locations:
                locations[tt[1]] = locations[tt[0]]
            elif tt[1] in locations:
                locations[tt[0]] = locations[tt[1]]
            if tt[1] == wanted_id:
                tt = tt[::-1]
            aliases[tt[0]] = tt[1]
        elif len(tt) > 2:
            print("......................")

    while True:
        prev = set(locations)
        for from_, (to_, d) in diff.items():
            if from_ in aliases:
                from_ = aliases[from_]
            if to_ in aliases:
                to_ = aliases[to_]
            if from_ not in locations and to_ in locations:
                locations[from_] = locations[to_] - d
            if to_ not in locations and from_ in locations:
                locations[to_] = locations[from_] - d  # sign?
        for mid, (A, B) in between.items():
            if mid in aliases:
                mid = aliases[mid]
            if A in aliases:
                A = aliases[A]
            if B in aliases:
                B = aliases[B]
            if A in locations and B in locations:
                locations[mid] = (locations[A] + locations[B]) / 2
                continue
            if mid in locations and B in locations:
                d = locations[mid] - locations[B]
                locations[A] = locations[mid] + d
                continue
            if mid in locations and A in locations:
                d = locations[mid] - locations[A]
                locations[B] = locations[mid] + d
                continue
        if set(locations) == prev:
            #...fail
            break

    # check if...
    tmp = defaultdict(set)
    for from_, (to_, d) in diff.items():
        tmp[to_].add(from_)
    print(list(sorted(map(len, tmp.values()))))

    @cache
    def get_location(id_):
        if id_ in locations:
            return locations[id_]
        if id_ in diff:
            to_, d = diff[id_]
            loc = get_location(to_) - d
            locations[id_] = loc
            return loc
        if id_ in between:
            from_, to_ = between[id_]
            loc = (get_location(from_) - get_location(to_)) / 2
            locations[id_] = loc
            return loc
        # ...
        for ii, d in diff.items():
            if ii == id_:
                print(id_)
                breakpoint()
        breakpoint()

    loc = get_location(wanted_id)
    return f"{int(loc.real)},{int(loc.imag)}"


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == "19379,10762"


# Part b
from sympy import solve, symbols


def b(data):
    equations = []
    symbls = []
    for line in data.splitlines():
        if "is at" in line:
            loc, _, _, coords = line.split(" ")
            x, y = map(int, coords.split(","))
            loc_x, loc_y = symbols(f"{loc}_x,{loc}_y")#, integer=True)
            equations.append(loc_x - x)
            equations.append(loc_y - y)
            symbls.extend([loc_x, loc_y])
        elif "from" in line:
            to_, _, coords, _, from_ = line.split(" ")
            dx, dy = map(int, coords.split(","))
            to_x, to_y, from_x, from_y = symbols(f"{to_}_x,{to_}_y,{from_}_x,{from_}_y")#, integer=True)
            equations.append(to_x - dx - from_x)  # sign
            equations.append(to_y - dy - from_y)
            symbls.extend([to_x, to_y, from_x, from_y])
        elif "between" in line:
            mid, _, _, A, _, B = line.split(" ")
            mid_x, mid_y, A_x, A_y, B_x, B_y = symbols(f"{mid}_x,{mid}_y,{A}_x,{A}_y,{B}_x,{B}_y")#, integer=True)
            equations.append(mid_x - (A_x + B_x) / 2)
            equations.append(mid_y - (A_y + B_y) / 2)
            symbls.extend([mid_x, mid_y, A_x, A_y, B_x, B_y])
        else:
            print("!!!!!!")
            exit()


    solution = solve(equations, list(set(symbls)), dict=True)
    print(solution)
    breakpoint()

    return f"{int(loc.real)},{int(loc.imag)}"


answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
