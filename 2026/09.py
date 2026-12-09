from dataclasses import dataclass

from aocd.models import Puzzle

YEAR = 2026
DAY = 9

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
@dataclass
class Trace:
    coord: complex
    neigh: set

    def __repr__(self):
        if self.neigh == set([self.coord + 1j, self.coord - 1j]):
            return "|"
        if self.neigh == set([self.coord + 1, self.coord - 1]):
            return "-"
        if self.neigh == set([self.coord + 1, self.coord + 1j]):
            return "F"
        if self.neigh == set([self.coord - 1, self.coord + 1j]):
            return "7"
        if self.neigh == set([self.coord + 1, self.coord - 1j]):
            return "L"
        if self.neigh == set([self.coord - 1, self.coord - 1j]):
            return "J"
        raise ValueError("repr")


def a(data):
    obstructions = set()
    damaged = set()
    traces = dict()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            coord = x + y * 1j
            if c == "#":
                obstructions.add(coord)
            elif c == ".":
                damaged.add(coord)
            elif c == "|":
                traces[coord] = Trace(coord, set([coord - 1j, coord + 1j]))
            elif c == "-":
                traces[coord] = Trace(coord, set([coord - 1, coord + 1]))
            elif c == "F":
                traces[coord] = Trace(coord, set([coord + 1j, coord + 1]))
            elif c == "7":
                traces[coord] = Trace(coord, set([coord + 1j, coord - 1]))
            elif c == "L":
                traces[coord] = Trace(coord, set([coord - 1j, coord + 1]))
            elif c == "J":
                traces[coord] = Trace(coord, set([coord - 1j, coord - 1]))
            else:
                raise ValueError("!!!")
        width = x + 1
    height = y + 1
    # Add border of obstructions
    for x in range(-1, width + 1):
        obstructions.add(x - 1j)
        obstructions.add(x + height * 1j)
    for y in range(-1, height + 1):
        obstructions.add(-1 + y * 1j)
        obstructions.add(width + y * 1j)
    # Add corners
    for coord in [0, width - 1, (height - 1) * 1j, width - 1 + (height - 1) * 1j]:
        if coord in traces or coord in obstructions:
            continue
        neigh = set([coord + 1, coord - 1j, coord - 1, coord + 1j])
        neigh -= obstructions
        traces[coord] = Trace(coord, neigh)
    # ...
    for y in range(height):
        for x in range(width):
            coord = x + y * 1j
            if coord in traces or coord in obstructions:
                continue
            neigh = set([coord + 1, coord - 1j, coord - 1, coord + 1j])
            neigh -= obstructions
            if len(neigh) == 2:
                traces[coord] = Trace(coord, neigh)
                continue
            tmp = set(traces) & neigh
            if len(tmp) == 2:
                traces[coord] = Trace(coord, tmp)
            elif len(tmp) == 1:
                n = tmp.pop()
                hmm = neigh & {n, n + 2, n - 2, n + 2j, n - 2j}
                if len(hmm) == 2:
                    traces[coord] = Trace(coord, hmm)
            if coord == 2:
                breakpoint()
    # Print
    for y in range(height):
        for x in range(width):
            coord = x + y * 1j
            if coord in obstructions:
                print("#", end="")
            elif coord in traces:
                print(traces[coord], end="")
            else:
                print(".", end="")
        print("")
    breakpoint()
    # Don't forget not to include the border in the result


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
puzzle.answer_a = answer


# Part b
def b(data):
    print(data)
    breakpoint()


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
