import datetime
import re

import numpy as np
from aocd.models import Puzzle

YEAR = 2020
DAY = 2

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    s = 0
    for line in data.splitlines():
        range, char, password = line.split(" ")
        lo, hi = map(int, range.split("-"))
        char = char[0]
        if lo <= password.count(char) <= hi:
            s += 1
    return s


for example in puzzle.examples:
    if example.answer_a:
        example_answer = a(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_a})")
        assert str(example_answer) == example.answer_a
answer = a(puzzle.input_data)
print("a:", answer)
assert answer == 474


# Part b
def b(data):
    s = 0
    for line in data.splitlines():
        range, char, password = line.split(" ")
        lo, hi = map(int, range.split("-"))
        char = char[0]
        if (lo <= len(password) and password[lo - 1] == char) ^ (
            hi <= len(password) and password[hi - 1] == char
        ):
            s += 1
    return s


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
assert answer == 745
