import re

import numpy as np
from aocd.models import Puzzle

YEAR = 2026
DAY = 2

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    waypoints = "roygbv" * 2
    program = data
    s = 0
    for i in data:
        current = waypoints[s % len(waypoints)]
        tmp = waypoints[waypoints.find(current):]
        if tmp[0] == i:
            tmp = tmp[1:]
            s += 1
        dist = tmp.find(i)
        #print(i, current, tmp, dist)
        #breakpoint()
        s += dist
    return s


answer = a(puzzle.input_data)
#answer = a("obbvb")
print("a:", answer)
breakpoint()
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
