from collections import Counter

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
#breakpoint()
#puzzle.answer_a = answer


# Part b
def b(data):
    waypoints = "roygbv" * 2
    instructions = Counter(data)
    s = 0
    while sum(instructions.values()) > 0:
        current = waypoints[s % len(waypoints)]
        tmp2 = waypoints[::-1]
        order_to_try = tmp2[tmp2.find(current):tmp2.find(current)+6]
        print(current, order_to_try)
        for best in order_to_try:
            if instructions[best] > 0:
                i = best
                break
        else:
            print("something wrong")
        instructions[i] -= 1
        tmp = waypoints[waypoints.find(current):]
        if tmp[0] == i:
            tmp = tmp[1:]
            s += 1
        dist = tmp.find(i)
        s += dist
    return s


#answer = b("rrbbyy")
answer = b(puzzle.input_data)
print("b:", answer)
breakpoint()
puzzle.answer_b = answer
