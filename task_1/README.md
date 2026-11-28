# Task 1. Counting islands

Count the number of islands on an M x N map, where 1 is land and 0 is ocean.
Cells are connected only horizontally and vertically, diagonal cells are separate islands.

## Solution

I used BFS. The algorithm goes through the map, and when it finds a 1, it counts a new island
and sets all connected land cells to 0, so they are not counted again.

Time complexity is O(M * N).

Code is in `islands.py`, test cases are in `test_cases.ipynb`.
