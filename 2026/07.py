from aocd.models import Puzzle
from sympy import solve, symbols

YEAR = 2026
DAY = 7

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data, wanted_id="SHOVEL"):
    equations = []
    symbls = []
    for line in data.splitlines():
        if "is at" in line:
            loc, _, _, coords = line.split(" ")
            x, y = map(int, coords.split(","))
            loc_x, loc_y = symbols(f"{loc}_x,{loc}_y")
            equations.append(loc_x - x)
            equations.append(loc_y - y)
            symbls.extend([loc_x, loc_y])
        elif "from" in line:
            to_, _, coords, _, from_ = line.split(" ")
            dx, dy = map(int, coords.split(","))
            to_x, to_y, from_x, from_y = symbols(f"{to_}_x,{to_}_y,{from_}_x,{from_}_y")
            equations.append(to_x - dx - from_x)
            equations.append(to_y - dy - from_y)
            symbls.extend([to_x, to_y, from_x, from_y])
        elif "between" in line:
            mid, _, _, A, _, B = line.split(" ")
            mid_x, mid_y, A_x, A_y, B_x, B_y = symbols(
                f"{mid}_x,{mid}_y,{A}_x,{A}_y,{B}_x,{B}_y"
            )
            equations.append(mid_x - (A_x + B_x) / 2)
            equations.append(mid_y - (A_y + B_y) / 2)
            symbls.extend([mid_x, mid_y, A_x, A_y, B_x, B_y])
        else:
            raise ValueError(f"Unknown instruction '{line}'")

    solution = solve(equations, list(set(symbls)), dict=True)
    solution = {k.name: v for k, v in solution[0].items()}
    return f"{int(solution[f"{wanted_id}_x"])},{int(solution[f"{wanted_id}_y"])}"


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == "19379,10762"


# Part b
def b(data):
    return a(data, wanted_id="X")


answer = b(puzzle.input_data)
print("b:", answer)
assert answer == "17818,10125"
