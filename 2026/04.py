from math import ceil
import numpy as np
from aocd.models import Puzzle

YEAR = 2026
DAY = 4

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    s = 0
    for line in data.splitlines():
        for i in range(1, len(line) + 1):
            pattern = line[:i]
            pattern = dict(enumerate(pattern))
            for j, l in enumerate(line):
                p_idx = j % len(pattern)
                if pattern[p_idx] == "?":
                    if l != "?":
                        pattern[p_idx] = l
                elif l != "?" and pattern[p_idx] != l:
                    break
            else:
                s += i
                break
        else:
            #breakpoint()
            s += i
        print(line, i, pattern)
    return s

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
