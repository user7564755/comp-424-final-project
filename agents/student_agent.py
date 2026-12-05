"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

# Simple exception to handle time limit
class SearchTimeout(Exception):
    pass

@register_agent("student_agent")          # do nchange this string
class StudentAgent(Agent):
    WIN_SCORE = 100000

    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        # Added
        self.deadline = 0.0
        self.nodes_visited = 0
        self.playable_lines = None
        self.win_length = None
        self.removed_piece = 0
        self.eval_table = [(1/300, 1/150, 1/70, 1/30, 1/8, 1/3), (1/300, 1/150, 1/70, 1/30, 1/5, 1/3), (1/600, 1/100, 1/70, 1/25, 1/5, 1/3)] # Tables based on what piece is removed, in order: small, medium, large. The tables are the eval value based on what piece is on the top of the tile, in order: opponent medium, opponent small, empty, player small, player medium, player large
        self.multiplier = (0, 1, 10, 100, 1000, 1000) # Multiplier for eval (cells in the line)

    def _init_playable_lines(self, board):
        """Creates a list of lists of tuples of integers, representing the playable lines of the game.
        List is created as a fully playable board, then the lines that are made useless by the blocked square
        are removed.
        """

        # Create list of lines (vert, horiz, diag)
        all_lines = (
            [[(row, col) for col in range(4)] for row in range(4)] +
            [[(row, col) for row in range(4)] for col in range(4)] +
            [[(i, i) for i in range(4)], [(i, 3-i) for i in range(4)]]
        )

        # Remove lines which are rendered un-playable by blocked tile
        self.playable_lines = [
            line for line in all_lines
            if all(board[row, col, 0] != OBSTACLE for row, col in line)
        ]

    def _threat(self, lines, owner, size, player):
        blocking = []
        threats = 0
        for line in lines:
            for r, c in line:
                piece_size = size[r][c]
                if owner[r][c] != player:
                    blocking.append((r, c, piece_size))

        if len(set(blocking)) <= 1:
            return False
        for cell in set(blocking):
            if cell[2] == -1 or cell[2] == 0:
                threats += 1
        return True if threats > 1 else False

    def _strength(self, owners, sizes, cur_player): # Owner is a flattened array of the top view of the board
        """
        How close `player` is to winning, summed over every playable line.
        Weights the strength by number of positions the player currently occupies and size of pieces in said positions.
        """
        board_strength = 0
        three_lines = []
        for lines in self.playable_lines: # Gives a strength of each line (summed cell strength x multiplier based on how many cells it contains)
            line_sum = 0
            dead_line = False
            for r, c in lines: # Gives the strength of each cell
                cell_owner = owners[r][c]
                if cell_owner == cur_player:
                    line_sum+=1
                elif cell_owner == 3-cur_player and sizes[r][c] == 2: # If your opponent has a Large piece in the line your strength is set to 0 (you can't win via that line)
                    dead_line = True
            if dead_line:
                continue
            three_lines.append(lines) if line_sum == 3 else 0
            board_strength += self.multiplier[line_sum]
        return board_strength+(0 if len(three_lines) <= 1 else (200 if self._threat(three_lines, owners, sizes, cur_player) else 0))

    def _evaluate(self, board, reserves, player):
        """
        Evaluates a given board for a score on how close the player is to winning (or negative for the opponent), returns a score.
        """

        # Get the opponent (is it player 1 or 2)
        opponent = 3 - player

        # Get the owners of the current top pieces on the board
        # top_view returns owners, and sizes. Convert both to lists
        owners, size = top_view(board)
        owners = owners.tolist()
        size = size.tolist()

        score = self._strength(owners, size, player) - self._strength(owners, size, opponent) # SCORE IS CURRENTLY A NUMBER BETWEEN APPROXIMATELY -1000 AND 1000

        return score



    def _negamax(self, board, reserves, player, depth, alpha, beta, ply_from_root):
        """
        Variant of the Minimax search algorithm. Good for zero-sum 2-player games as the value of one player is the
        negation of the value to the other player. Functionally identical to minimax in all other respects, but with
        simplified implementation.
        This version integrates a timer self-check every x number of nodes
        """

        # Keep track of nodes visited
        self.nodes_visited += 1

        # Time check every 512 nodes, raise the time exception if close to the self-appointed deadline
        if (self.nodes_visited & 511) == 0:
            if time.perf_counter() >= self.deadline:
                raise SearchTimeout()

        opponent = 3 - player

        # Is there already a winner. If so who and return
        winner = check_winner(board, last_mover=opponent)
        if winner !=0:
            if winner != player:
                return -(self.WIN_SCORE - ply_from_root)
            return (self.WIN_SCORE - ply_from_root)

        # Base case
        if depth == 0:
            return self._evaluate(board, reserves, player)

        moves = get_valid_moves(board, reserves, player)

        # MOves is empty -> no more valid moves from this position, end search
        if not moves:
            return -(self.WIN_SCORE - ply_from_root)

        best_score = -float('inf')

        # Iterate through all valid moves and score, update alpha, beta
        for mv in moves:
            b, rv = copy_state(board, reserves)
            execute_move(b, rv, player, mv)

            score = -self._negamax(b, rv, opponent, depth - 1, -beta, -alpha, ply_from_root + 1)

            if score > best_score:
                best_score = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """

        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        # Time constraint setup
        start = time.perf_counter()
        safety_margin = 0.20
        self.deadline = start + STEP_TIME_LIMIT - safety_margin
        soft_deadline = start + 0.5 * (STEP_TIME_LIMIT - safety_margin)
        self.nodes_visited = 0

        # On first call, gather playable lines for this board and find what piece the removed piece is
        if self.playable_lines is None:
            self._init_playable_lines(board)
            for piece in range(0,3):
                if reserves[player][piece] == 2:
                    self.removed_piece = piece


        # Update moves every step, shortcut if only one valid move
        moves = get_valid_moves(board, reserves, player)
        if len(moves) == 1:
            return moves[0]
        best_move = moves[0]

        # Time constraint logic is wrapped in a try-except block. The search algorithm handles time checks, step()
        # just waits for the exception to be raised and then returns the best move at time of cutoff
        try:
            # Iterative deepening search
            for depth in range(1, MAX_PLIES + 1):
                if depth>1:
                    # Soft time check (probably not necessary)
                    if (time.perf_counter()) >= soft_deadline:
                        break

                    # Place best_move at the front of the list
                    if best_move != moves[0]:
                        index = moves.index(best_move)
                        moves.insert(0,moves.pop(index))

                # Initiate alpha-beta pruining params
                alpha = -float('inf')
                beta = float('inf')

                this_depth_best = None

                # Search for the best move to make for this turn
                for mv in moves:
                    b, rv = copy_state(board, reserves)
                    execute_move(b, rv, player, mv)

                    # Call to search algo
                    score = -self._negamax(b, rv, opponent, depth - 1, -beta, -alpha, 1)

                    # Updates
                    if score > alpha:
                        alpha = score
                        this_depth_best = mv

                best_move = this_depth_best

                if alpha >= self.WIN_SCORE - MAX_PLIES:
                    break

                if this_depth_best is not None: best_move = this_depth_best

        # Handle exception thrown by algo
        except SearchTimeout:
            pass

        return best_move
