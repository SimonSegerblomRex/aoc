import queue
from collections import defaultdict

from aocd.models import Puzzle

YEAR = 2026
DAY = 12

puzzle = Puzzle(year=YEAR, day=DAY)


def a_star(start, goal, walls):
    def h(node):
        return int(abs(goal.real - node.real) + abs(goal.imag - node.imag))

    open_set = queue.PriorityQueue()
    # (f_score, dummy, pos)
    open_set.put((0, 0, start))

    g_score = defaultdict(lambda: 1 << 30)
    g_score[start] = 0

    f_score = defaultdict(lambda: 1 << 30)
    f_score[start] = h(start)

    i = 1
    while not open_set.empty():
        _, _, curr_pos = open_set.get()
        if curr_pos == goal:
            return int(g_score[curr_pos])

        dirs = {1, -1j, -1, 1j}
        for dir in dirs:
            next_node = curr_pos + dir
            if next_node in walls:
                continue
            tentative_g_score = g_score[curr_pos] + 1
            if tentative_g_score < g_score[next_node]:
                g_score[next_node] = tentative_g_score
                f_score[next_node] = tentative_g_score + h(next_node)
                open_set.put(
                    (
                        f_score[next_node],
                        i,
                        next_node,
                    )
                )
                i += 1


class MunRoom:

    def __init__(self, data):
        walls = set()
        for y, line in enumerate(data.splitlines()):
            for x, c in enumerate(line):
                coord = x + y * 1j
                match c:
                    case "#":
                        walls.add(coord)
        width = x + 1
        height = y + 1

        mid_x = (width - 1) // 2
        mid_y = (height - 1) // 2

        doors = {
            "left": 0 + mid_y * 1j,
            "up": mid_x + 0 * 1j,
            "right": width - 1 + mid_y * 1j,
            "down": mid_x + (height - 1) * 1j,
        }

        # Add walls to avoid shortcuts
        walls.add(doors["left"] - 1)
        walls.add(doors["up"] - 1j)
        walls.add(doors["right"] + 1)
        walls.add(doors["down"] + 1j)

        # Figure out shortest path between all doors
        self._door_to_door = {}
        for start in doors:
            for goal in doors:
                if goal == start:
                    continue
                self._door_to_door[(start, goal)] = a_star(
                    doors[start], doors[goal], walls
                )


# Part a
def a(data):
    rec_rooms = {}
    mun_rooms = {}
    for subdata in data.split("\n\n\n"):
        name, rec, mun = subdata.split("\n\n")
        name = name.split(" ")[1][1]
        rec_rooms[name] = rec
        mun_rooms[name] = MunRoom(mun)
    rec_rooms["T"]
    breakpoint()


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
