"""Student agent: edit ONLY this file."""
import math
import random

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
        self.ply_strike = random.randint(1,25) # This should be modified to fit whenever you want a strike and should be removed when done testing
        self.ply = 0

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

    def _evaluate(self, board, reserves, player):
        """
        Evaluates a given board for a given, returns a score.
        Weights the score by number of positions the player currently occupies. Weights scale exponentially as number
        opf positions dominated by the play increases on a given line.
        """

        # Get the opponent (is it player 1 or 2)
        opponent = 3 - player

        # Get the owners of the current top pieces on the board
        # top_view returns owners, and sizes. Discard sizes for now
        owners, _ = top_view(board)
        owners = owners.tolist()

        # Exponentially scaling weights
        weights = (0,1,10,100, 1000)
        score = 0

        # Iterate line by line to generate score for this board
        for line in self.playable_lines:
            player_count = 0
            opp_count = 0

            for row, col in line:
                cell_owner = owners[row][col]
                if cell_owner == player:
                    player_count += 1
                elif cell_owner == opponent:
                    opp_count += 1

            # Lines for a player where no opponent dominates are potential winners, weight accordingly
            if opp_count == 0 and player_count > 0:
                score += weights[player_count]
            elif player_count == 0 and opp_count > 0:
                score -= weights[opp_count]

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

        # Moves is empty -> no more valid moves from this position, end search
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

        # Start the clock
        start = time.perf_counter()

        # On first call, gather playable lines for this board
        if self.playable_lines is None:
            self._init_playable_lines(board)

        self.ply += 1

        # Strike checking (THIS IS CURRENTLY BROKEN, IT IS POSSIBLE THAT A RANDOM MOVE LOSES YOU THE GAME)
        strike_chance = 0   # Chance of using a strike
        if (check_winner(board, opponent)) == 0: # Makes sure you aren't about to win
            max_score = -math.inf
            moves = get_valid_moves(board, reserves, player)
            for move in moves: # Checks each possible move to find the average move cost of a move
                b, r  = copy_state(board, reserves)
                execute_move(b, r, player, move)
                if check_winner(b, player) == player: # Checks if you can win
                    strike_chance = 0
                    break
                score = self._evaluate(b, r, player)
                if score > max_score:
                    max_score = score
                strike_chance += score
            if moves:
                strike_chance = max_score-(strike_chance/len(moves)) # This is the "gap" between the best move your random could pull and the average the random will use (aka how much it will hurt you)


        # Time constraint setup
        safety_margin = 0.20
        if self.ply_strike == self.ply and strike_chance <= 50: # The first part of this is just for testing (randomized strikes) and the second part needs to be calibrated to the eval function
            self.deadline = start + STEP_HARD_LIMIT - safety_margin
            soft_deadline = start + 0.5 * (STEP_HARD_LIMIT - safety_margin)
        else:
            self.deadline = start + STEP_TIME_LIMIT - safety_margin
            soft_deadline = start + 0.5 * (STEP_TIME_LIMIT - safety_margin)
        self.nodes_visited = 0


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
