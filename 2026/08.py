import re

import numpy as np
from aocd.models import Puzzle

YEAR = 2026
DAY = 8

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
def a(data):
    seed, start, length = [line.split(" ")[-1] for line in data.splitlines()]
    start = int(start)
    length = int(length)
    password = seed
    for i in range(start+length):
        password += password[i:i + i + 1][::-1]
        if len(password) >= start:
            if len(password[start - 1:]) >= length:
                break
    breakpoint()
    print(password[start - 1: start - 1 + length])
    return password[start - 1: start - 1 + length]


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
