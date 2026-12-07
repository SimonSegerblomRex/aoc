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
    for line in data.splitlines():
        if "is at" in line:
            loc, _, _, coords = line.split(" ")
            x, y = map(int, coords.split(","))
            locations[loc] = x + y *1j
        elif "from" in line:
            to_, _, coords, _, from_ = line.split(" ")
            dx, dy = coords.split(",")
            d = (-1 if dx[0] == "-" else 1 ) * int(dx[1:]) + (-1 if dy[0] == "-" else 1 ) * 1j * int(dy[1:])
            diff[to_] = from_, -d
            #diff[from_] = to_, d
        elif "between" in line:
            mid, _, _, A, _, B = line.split(" ")
            between[mid] = A, B
        else:
            print("!!!!!!")
            exit()

    while True:
        prev = set(locations)
        for from_, (to_, d) in diff.items():
            if from_ not in locations and to_ in locations:
                locations[from_] = locations[to_] - d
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
        print("...")
        breakpoint()

    loc = get_location(wanted_id)
    return f"{int(loc.real)},{int(loc.imag)}"


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == "19379,10762"


# Part b
def b(data):
    #... X same as NBG...
    tmp = a(data, wanted_id="FDSR")
    breakpoint()
    return a(data, wanted_id="NBG")


answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
