from aocd.models import Puzzle
from sympy import Symbol
from sympy.solvers.solveset import linear_eq_to_matrix, linsolve

YEAR = 2026
DAY = 7

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, wanted_id="SHOVEL"):
    equations_x = []
    equations_y = []
    symbls = set()
    for line in data.splitlines():
        if "is at" in line:
            loc, _, _, coords = line.split(" ")
            x, y = map(int, coords.split(","))
            loc_s = Symbol(loc)
            equations_x.append(loc_s - x)
            equations_y.append(loc_s - y)
            symbls.add(loc_s)
        elif "from" in line:
            to_, _, coords, _, from_ = line.split(" ")
            dx, dy = map(int, coords.split(","))
            to_s, from_s = Symbol(to_), Symbol(from_)
            equations_x.append(to_s - dx - from_s)
            equations_y.append(to_s - dy - from_s)
            symbls |= set([to_s, from_s])
        elif "between" in line:
            mid, _, _, A, _, B = line.split(" ")
            mid_s, A_s, B_s = Symbol(mid), Symbol(A), Symbol(B)
            equations_x.append(mid_s - (A_s + B_s) / 2)
            equations_y.append(mid_s - (A_s + B_s) / 2)
            symbls |= set([mid_s, A_s, B_s])
        else:
            raise ValueError(f"Unknown instruction '{line}'")

    symbls = list(symbls)

    out = []
    for equations in [equations_x, equations_y]:
        A = linear_eq_to_matrix(equations, symbls)
        (sol,) = linsolve(A, symbls)
        result = {s.name: v for s, v in zip(symbls, sol)}
        out.append(str(result[wanted_id]))

    return ",".join(out)


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == "19379,10762"


# Part b
def b(data):
    return a(data, wanted_id="X")


answer = b(puzzle.input_data)
print("b:", answer)
assert answer == "17818,10125"
