"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key, LINES, check_move_validity)
from constants import *
import numpy as np
import time

# transposition table flags
LOWERBOUND, UPPERBOUND, EXACT = 0, 1, 2

# hard-coded for now, might change the value or set it dynamically later
TIME_MARGIN = 0.1

def debug(msg):
    print("student_agent:", msg)

def undo_move(board, reserves, player, move):
    """
    Undoes the move for player from the state. Assumes the move was valid and was actually performed.
    Changes board and reserves in place.
    """
    if move.is_placement():
        reserves[player, move.size] += 1
    else:
        r, c = move.src
        board[r, c, move.size] = player
    r, c = move.dest
    board[r, c, move.size] = EMPTY

# Simple exception to handle time limit
class SearchTimeout(Exception):
    pass

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        start = time.perf_counter()
        super().__init__()
        self.name = "StudentAgent"
        self.is_on_first_move = True
        self.plies_left = None

        self.nodes_visited = 0
        # transposition table stores tuples of (
        # TODO: when you retrieve from transposition table, check by symmetry if there is the state from the opponent's perspective
        self.transposition_table = {}
        self.rng = np.random.default_rng()
        self.winnable_lines = None

    def check_time(self, stop_time):
        # check the time
        self.nodes_visited += 1
        if (self.nodes_visited & ((1<<10)-1)) == 0 and time.perf_counter() > stop_time:
            raise SearchTimeout()

    def compute_points(self, board, reserves, player, owners, sizes):
        piece_coefficients = [1, 2, 4]
        #movable_sizes_on_the_board = sizes[np.where(owners == player)]
        #movable_points = (
        #    movable_sizes_on_the_board.shape[0]
        #    + np.sum(movable_sizes_on_the_board)
        #    + np.dot(reserves[player, :], np.array([1, 2, 3])
        #)
        n_movable_pieces = np.count_nonzero(owners == player) + np.sum(reserves[player, :])

        points_on_top_of_lines_of_n = [0, 0, 0, 0]
        for line in self.winnable_lines:
            points_on_top = 0
            n_pieces = 0
            for row, col in line:
                owner = owners[row, col]
                if owner == player:
                    points_on_top += piece_coefficients[sizes[row, col]]
                    n_pieces += 1
            points_on_top_of_lines_of_n[n_pieces-1] += points_on_top

        no_guaranteed_loss = 1
        return (
            no_guaranteed_loss
            + points_on_top_of_lines_of_n[0]
            + 4*points_on_top_of_lines_of_n[1]
            + 16*points_on_top_of_lines_of_n[2]
            + n_movable_pieces
        )

    def evaluate(self, board, reserves, player, stop_time):
        """
        Estimates player's score when it's player's turn to move (opponent is the last mover)
        Returns a value beween -1 and 1: -1 means guaranteed loss for player, 1 means guaranteed win
        """
        self.check_time(stop_time)
        # TODO: for each winnable line, check the number of pieces:
        # the other player has 4 already and you have 4 already: you win
        # the other player has 4 already and you have less than 4: you lose
        # the other player has less than 4 and you have 3 non-blocked already and a piece to move there (that doesn't reveal): you win
        # the other player has at least 2 independent and nonblocked lines of 3: you lose
        # the other player has exactly 1 nonblocked line of 3 already, but can win by blocking it: you win
        # the other player has exactly 1 nonblocked line of 3 already, and blocking it can't make you win: ?
        #
        # a covered piece on a line is still good, but less than a non-covered piece

        # TODO: first check if either of the players has won
        # TODO: second check if either of the players can force a win
        # third compute the score

        owners, sizes = top_view(board)

        turn_advantage = 2
        player_points = self.compute_points(board, reserves, player, owners, sizes) + turn_advantage
        opponent_points = self.compute_points(board, reserves, 3 - player, owners, sizes)
        # normalize to a score between -1 and 1
        score = 2*player_points/(player_points + opponent_points) - 1
        assert(score >= -1 and score <= 1)
        return score

    def negamax(self, board, reserves, player, depth_left, plies_left, alpha, beta, stop_time):
        """
        returns the estimated score for player when it's player's turn to move (opponent is the last mover)
        """
        self.check_time(stop_time)

        opponent = 3 - player

        original_alpha = alpha

        tt_entry = self.transposition_table.get(state_key(board, reserves, player))
        if tt_entry is not None:
            tt_entry_depth, tt_entry_score, tt_entry_flag = tt_entry
            if tt_entry_depth >= depth_left and (
                    tt_entry_flag == EXACT
                    or (tt_entry_flag == LOWERBOUND and tt_entry_score >= beta)
                    or (tt_entry_flag == UPPERBOUND and tt_entry_score <= alpha)
                    ):
                return tt_entry_score, None # TODO: verify whether we should store and return the move

        # check if there is already a winner
        winner = check_winner(board, last_mover=opponent)
        if winner == player:
            return 1, None # player wins
        elif winner == opponent:
            return -1, None # opponent wins

        if plies_left == 0:
            return 0, None # draw

        if depth_left == 0:
            return self.evaluate(board, reserves, player, stop_time), None

        # TODO: if plies_left == 1, we win iff there is a line with 3 of our pieces and the remaining square can be covered by another piece. otherwise, tie. Therefore, we can skip the usual checks.

        # TODO: How do we get the moves? Function parameter or get_valid_moves or something else?
        moves_and_scores = []
        # move ordering
        # NOTE: it's player's turn to move
        for move in get_valid_moves(board, reserves, player): 
            execute_move(board, reserves, player, move)
            # try to retrieve score from shallower search depth
            tt_entry = self.transposition_table.get(state_key(board, reserves, opponent))
            if tt_entry is not None:
                _, opponent_score, _ = tt_entry
                score = -opponent_score
            else:
                score = 0
            #else if depth_left > 1: # otherwise use evaluation function
            #    score = -self.evaluate(board, reserves, opponent, stop_time)
            moves_and_scores.append((move, score))
            undo_move(board, reserves, player, move)
        if not moves_and_scores:
            return -1, None # player loses because they have no moves
        # sort moves, with best moves (for player) first
        moves_and_scores.sort(key=lambda x: x[1], reverse=True)

        best_score = -float('inf') # best score for player
        best_move = None
        for move, _ in moves_and_scores:
            # execute directly on the board and then undo the move to save space
            execute_move(board, reserves, player, move)
            opponent_score, _ = self.negamax(board, reserves, opponent, depth_left - 1, plies_left - 1, -beta, -alpha, stop_time)
            player_score = -opponent_score
            undo_move(board, reserves, player, move)
            if player_score > best_score:
                best_score = player_score
                best_move = move
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break

        # store in transposition table
        if best_score <= original_alpha:
            tt_entry_flag = UPPERBOUND
        elif best_score >= beta:
            tt_entry_flag = LOWERBOUND
        else:
            tt_entry_flag = EXACT
        self.transposition_table[state_key(board, reserves, player)] = (
            depth_left,
            best_score,
            tt_entry_flag,
        )

        return best_score, best_move


    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.

        # TODO: detect and avoid cycles of repeated moves when choosing between 2 otherwise equal moves
        # TODO: detect endgame: greedy or multiple lines thing
        # TODO: order moves (e.g. wins and blocks first). sample certain square types and piece types first
        # (e.g. center first, large first, pieces already on the board vs reserve, depending on what is actually best).
        # TODO: use a compact state representation
        # TODO: handle when the transposition table becomes too big (out of memory), (e.g. flush it)
        # TODO: use a perfect hash table
        # TODO: implement Zobrist hashing (or use provided hash function if it's good)
        # TODO: use principal variation search

        debug("step")
        stop_time = start + STEP_TIME_LIMIT - TIME_MARGIN
        if self.is_on_first_move:
            self.plies_left = MAX_PLIES if player == 1 else MAX_PLIES-1
            self.winnable_lines = [
                line for line in LINES[WIN_LENGTH]
                if all(board[row, col, 0] != OBSTACLE for row, col in line)
            ]

        best_move = None
        try:
            for depth in range(1, self.plies_left):
                # we copy the state to keep a clean copy (just to be safe)
                # because when the time runs out we don't undo the move
                board_copy, reserves_copy = copy_state(board, reserves)
                _, move = self.negamax(board_copy, reserves_copy, player, depth, self.plies_left, -float('inf'), float('inf'), stop_time)
                if move is not None:
                    best_move = move
        # TODO: remove the specification of SearchTimeout for final result (so that errors won't make us forfeit)
        except SearchTimeout:
            pass
        except Exception as e:
            debug(f"exception: {e}")

        debug(f"max depth tried: {depth}")

        if best_move is None:
            debug("best_move is None, picked a random move")
            best_move = random_move(board, reserves, player, rng=self.rng)

        self.is_on_first_move = False
        self.plies_left -= 2 # played a move and the opponent will play a move
        # TODO: remove this debug
        if not check_move_validity(board, reserves, player, best_move):
            debug(f"invalid move {best_move}")
        return best_move
