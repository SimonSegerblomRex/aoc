from aocd.models import Puzzle

YEAR = 2026
DAY = 4

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    s = 0
    for line in data.splitlines():
        for p_length in range(1, len(line) + 1):
            pattern = dict(enumerate(line[:p_length]))
            for l_idx, l_ch in enumerate(line):
                p_idx = l_idx % p_length
                if pattern[p_idx] == "?":
                    pattern[p_idx] = l_ch
                elif l_ch not in ("?", pattern[p_idx]):
                    break
            else:
                break
        s += p_length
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
