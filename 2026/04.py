from math import ceil

from aocd.models import Puzzle

YEAR = 2026
DAY = 4

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    s = 0
    for line in data.splitlines():
        for i in range(1, len(line) + 1):
            pattern = dict(enumerate(line[:i]))
            for j, l in enumerate(line):
                p_idx = j % len(pattern)
                if pattern[p_idx] == "?":
                    pattern[p_idx] = l
                elif l not in ("?", pattern[p_idx]):
                    break
            else:
                s += i
                break
        else:
            s += i
    return s


answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 8124


# Part b
def b(data):
    return a("".join(data.splitlines()))


answer = b(puzzle.input_data)
print("b:", answer)
assert answer == 1574
