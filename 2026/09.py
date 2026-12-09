from aocd.models import Puzzle

YEAR = 2026
DAY = 9

puzzle = Puzzle(year=YEAR, day=DAY)


# Part a
class Tile:

    def __init__(self, coord, type_):
        self._coord = coord
        self._type = type_
        self._connections = None
        self._print_time = 0
        self._update_connections()

    @property
    def print_time(self):
        return self._print_time

    @property
    def coord(self):
        return self._coord

    @property
    def right(self):
        return self._coord + 1

    @property
    def up(self):
        return self._coord - 1j

    @property
    def left(self):
        return self._coord - 1

    @property
    def down(self):
        return self._coord + 1j

    @property
    def neighbours(self):
        return {self.right, self.up, self.left, self.down}

    @property
    def type(self):
        return self._type

    @type.setter
    def type(self, _type):
        self._type = _type
        self._update_connections()

    @property
    def connections(self):
        return self._connections

    @connections.setter
    def connections(self, connections):
        if len(connections) > 4:
            raise ValueError(f"Too many connections: {len(connections)}")
        if len(connections | set([self.right, self.up, self.left, self.down])) > 4:
            raise ValueError(f"Non-neighbour connections!")
        self._update_type(connections)
        self._update_connections()

    def _update_connections(self):
        match self._type:
            case "#":
                self._connections = frozenset()
            case ".":
                self._connections = frozenset([self.left, self.up, self.right, self.down])
            case "|":
                self._connections = frozenset([self.up, self.down])
                self._print_time = 2
            case "-":
                self._connections = frozenset([self.left, self.right])
                self._print_time = 3
            case "F":
                self._connections = frozenset([self.down, self.right])
                self._print_time = 5
            case "7":
                self._connections = frozenset([self.down, self.left])
                self._print_time = 7
            case "L":
                self._connections = frozenset([self.up, self.right])
                self._print_time = 11
            case "J":
                self._connections = frozenset([self.up, self.left])
                self._print_time = 13
            case _:
                raise ValueError(f"Unsupported type for connections: {self._type}")

    def _update_type(self, connections):
        if connections == {}:
            self._type = "#"
        elif connections == {self.left, self.up, self.right, self.down}:
            self._type = "."
        elif connections == {self.up, self.down}:
            self._type = "|"
        elif connections == {self.left, self.right}:
            self._type = "-"
        elif connections == {self.down, self.right}:
            self._type = "F"
        elif connections == {self.down, self.left}:
            self._type = "7"
        elif connections == {self.up, self.right}:
            self._type = "L"
        elif connections == {self.up, self.left}:
            self._type = "J"
        else:
            raise ValueError(f"Unsupported connections: {connections}")

    def __repr__(self):
        return self._type


def print_grid(coords, width, height):
    for y in range(height):
        for x in range(width):
            print(coords[x + y * 1j], end="")
        print("")


def a(data):
    coords = dict()
    for y, line in enumerate(data.splitlines()):
        for x, c in enumerate(line):
            coord = x + y * 1j
            coords[coord] = Tile(coord, c)
        width = x + 1
    height = y + 1
    # Add border of obstructions
    for x in range(-1, width + 1):
        left_border_coord = x - 1j
        right_border_coord = x + height * 1j
        coords[left_border_coord] = Tile(left_border_coord, "#")
        coords[right_border_coord] = Tile(right_border_coord, "#")
    for y in range(-1, height + 1):
        upper_border_coord = -1 + y * 1j
        lower_border_coord = width + y * 1j
        coords[upper_border_coord] = Tile(upper_border_coord, "#")
        coords[lower_border_coord] = Tile(lower_border_coord, "#")
    # ...
    updated = True
    while updated:
        updated = False
        for y in range(height):
            for x in range(width):
                tile = coords[x + y * 1j]
                if tile.type == ".":
                    possible_connections = set()
                    fixed_connections = set()
                    for neighbour in tile.neighbours:
                        if tile.coord in coords[neighbour].connections:
                            if coords[neighbour].type != ".":
                                fixed_connections.add(neighbour)
                            possible_connections.add(neighbour)
                    if len(fixed_connections) == 2:
                        tile.connections = fixed_connections
                        updated = True
                    elif len(possible_connections) == 2:
                        tile.connections = possible_connections
                        updated = True

    print_grid(coords, width, height)
    s = 0
    for y in range(height):
        for x in range(width):
            s += coords[x + y * 1j].print_time * (1 + y + 1000 * x)
    return s


answer = a(puzzle.input_data)
print("a:", answer)
puzzle.answer_a = answer


# Part b
def b(data):
    breakpoint()


for example in puzzle.examples:
    if example.answer_b:
        example_answer = b(example.input_data)
        print(f"Example answer: {example_answer} (expecting: {example.answer_b})")
        assert str(example_answer) == example.answer_b
answer = b(puzzle.input_data)
print("b:", answer)
puzzle.answer_b = answer
