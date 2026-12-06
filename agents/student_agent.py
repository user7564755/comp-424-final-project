"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time


FULL = 0xFFFF
ALL_LINES = (
    0x000F, 0x00F0, 0x0F00, 0xF000, # rows
    0x1111, 0x2222, 0x4444, 0x8888, # cols
    0x8421, 0x1248                  # diags
)

# Simple exception to handle time limit
class SearchTimeout(Exception):
    pass


def encode_state(board, reserves):
    """Encode the board (given as a numpy array) as a bitboard representation.
    Runs once in step()
    """
    # Initialize ints, one for each game piece + 1 for the obstacle position
    bb = [0, 0, 0, 0, 0, 0]
    obs = 0

    # Iterate through all 16 squares, selectively flip each bit depending if there's a piece on a square
    for row in range(4):
        for col in range(4):
            # Set bit for this square
            bit = 1 << (row * 4 + col)
            # Iterate through all three sizes and check if a piece of the
            for size in range(3):
                val = board[row, col, size]
                # Turn on bit for player 1 if this player's goblet of this size is on square
                if val == 1:
                    bb[size] |= bit
                # Same but for player 2
                elif val == 2:
                    bb[3 + size] |= bit
                # Turn on if obstacle on this square
                elif val == OBSTACLE:
                    obs |= bit

    # Flatten reserves in plain python list -> copy reserves from numpy, cast as plain int
    res = [
        int(reserves[1, 0]), int(reserves[1, 1]), int(reserves[1, 2]),
        int(reserves[2, 0]), int(reserves[2, 1]), int(reserves[2, 2]),
    ]

    return bb, res, obs

def get_tops(bb):
    """Get 16-bit masks representing the positions on the board that have uncovered pieces for each player"""
    # Unpack board masks for each piece
    s1, m1, l1, s2, m2, l2 = bb
    # Find blockers: a square with any L, squares with any either M or L piece
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l

    # Filter by player. All L pieces stay visible, otherwise keep any uncovered M or S size.
    top1 = l1 | (m1 & ~any_l) | (s1 & ~any_ml)
    top2 = l2 | (m2 & ~any_l) | (s2 & ~any_ml)
    return top1, top2

def decode_move(mv):
    """ Decodes the bitboard (src, dest, size) move into a Move object
    src: move comes from reserve or board position
    dest: index of where it is placed"""
    src, dest, size = mv
    return Move(None if src < 0 else divmod(src, 4), divmod(dest, 4), size)


def apply_move(bb, res, player, mv):
    """Plays the move for the given player, updates bitboard and reserve
    Mutates the bitboard and reserve in place to avoid copying, ie: flips bits in place"""
    src, dest, size = mv
    index = (0 if player == 1 else 3) + size

    # Decrement player reserve if moved played from reserve, else: move on board
    if src < 0:
        res[index] -= 1
    else:
        bb[index] &= ~(1 << src)

    # Place the piece -> bitwise OR (flip dest bit)
    bb[index] |= 1 << dest

def undo_move(bb,res, player, mv):
    """ Undoes the move made by player, updates bitboard and reserve"""
    src, dest, size = mv
    index = (0 if player == 1 else 3) + size
    bb[index] &= ~(1 << dest)

    # Put piece back in reserve if moved played from reserve, else: undo move on board
    if src < 0:
        res[index] += 1
    else:
        bb[index] |= (1 << src)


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
        self.obs = 0
        # Transposition table
        # key: (depth, score, flag, best_move) with flags 0: equal, 1: lower (alpha cut), 2: upper (beta cutoff)
        self.tt = {}

    def _init_playable_lines(self, obs):
        """Creates a list of lists of tuples of integers, representing the playable lines of the game.
        List is created as a fully playable board, then the lines that are made useless by the blocked square
        are removed.
        """
        # Remove lines which are rendered un-playable by blocked tile
        self.playable_lines = tuple(mask for mask in ALL_LINES if not (mask & obs))

    def _check_winner_bb(self, bb, last_mover):
        """Checks if there's a winner after last_mover's move"""
        top1, top2 = get_tops(bb)
        mine, theirs = (top1, top2) if last_mover == 1 else (top2, top1)

        # Bitboard check: if players line & line mask equal then all four squares on that line are occupied: player wins
        # All lines where 4-in-a-row is possible are pre-computed in _init_playable_lines
        # Check opponent line first (game rule)
        for mask in self.playable_lines:
            if (theirs & mask) == mask:
                return 3 - last_mover

        for mask in self.playable_lines:
            if (mine & mask) == mask:
                return last_mover

        return 0


    def _gen_moves_bb(self,bb, res, player):
        """Generate every possible legal move for the given player"""
        # Fetch current board state
        s1, m1, l1, s2, m2, l2 = bb
        any_l = l1 | l2
        any_ml = m1 | m2 | any_l
        # Start with all 16 squares, clear obstacle
        free = FULL & ~self.obs

        # Get legal move destination masks
        dest_masks = (
            free & ~(s1 | s2 | any_ml), # all completely empty squares
            free & ~any_ml,             # clear any M and L pieces, only empty and squares with S
            free & ~any_l,              # clear squares with L pieces, only epmty, S, M
        )

        # Get squares where the top pieces are the opponent's -> gobble targets
        top1, top2 = get_tops(bb)
        opp_top = top2 if player == 1 else top1
        base = 0 if player == 1 else 3

        # Lists for move ordering -> gobbling has higher precedence than placing on empty or own piece (quiet move)
        gobbles = []
        quiets = []

        # Generate placements from piece reserve
        # Iterate through piece sizes, check if a piece of this size is in reserve, if yes get dest mask for that size
        for size in (2, 1, 0):
            if res[base + size]:
                d = dest_masks[size]
                while d:
                    # get legal squares one at a time and convert into a square index
                    low = d & -d
                    dst = low.bit_length() - 1
                    # Classify as a gobble move or quiet move
                    if low & opp_top:
                        gobbles.append((-1, dst, size))
                    else:
                        quiets.append((-1, dst, size))
                    # {Position calculated, erase bit from d, move along
                    d ^= low

        # Generate board moves
        if ALLOW_MOVES:
            # Get possible liftable pieces
            own_top = (bb[base] & ~any_ml, bb[base + 1] & ~any_l, bb[base +2])
            # Iterate through piece sizes, extract a movable pieces bit and square index
            for size in (2, 1, 0):
                src_mask = own_top[size]
                while src_mask:
                    sb = src_mask & -src_mask
                    src_mask ^= sb
                    src = sb.bit_length() - 1
                    # Prevent a non-move (a piece getting placed where it already was)
                    d = dest_masks[size] & ~sb
                    while d:
                        # Extra legal moves for that piece
                        low = d & -d
                        dst = low.bit_length() - 1
                        if low & opp_top:
                            gobbles.append((src, dst, size))
                        else:
                            quiets.append((src, dst, size))
                        d ^= low

        # Append the two lists together, all legal moves for this game state ordered
        return gobbles + quiets

    def _evaluate(self, bb, player):
        """
        Evaluates a given board for a given, returns a score.
        Weights the score by number of positions the player currently occupies. Weights scale exponentially as number
        opf positions dominated by the play increases on a given line.
        """

        top1, top2 = get_tops(bb)
        mine, theirs = (top1, top2) if player == 1 else (top2, top1)
        weights = (0, 1, 10, 100, 1000)
        score = 0

        for mask in self.playable_lines:
            a = mine & mask
            b = theirs & mask
            if a and not b:
                score += weights[a.bit_count()]
            elif b and not a:
                score -= weights[b.bit_count()]

        return score



    def _negamax(self, bb, reserves, player, depth, alpha, beta, ply_from_root):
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
        winner = self._check_winner_bb(bb, opponent)

        if winner !=0:
            if winner != player:
                return -(self.WIN_SCORE - ply_from_root)
            return (self.WIN_SCORE - ply_from_root)

        # Base case
        if depth == 0:
            return self._evaluate(bb, player)


        # Search modified with transposition table
        # Snapshot of original bound, look up current board state to see if it exists in the TT
        orig_alpha = alpha
        key = (*bb, *reserves, player)
        entry = self.tt.get(key)
        tt_move = None

        # Entry in TT exists, unpack
        if entry is not None:
            e_depth, e_score, e_flag, tt_move = entry
            # Check depth of cached result, has to be searched at least as deep as current depth
            if e_depth >= depth:
                if e_score >= self.WIN_SCORE - MAX_PLIES:
                    e_score -= ply_from_root
                elif e_score <= -(self.WIN_SCORE - MAX_PLIES):
                    e_score += ply_from_root

                # Check minimax bound
                if e_flag == 0:
                    return e_score
                elif e_flag == 1:
                    if e_score > alpha:
                        # Current score is larger (earlier beta cutoff) ->Tighten bound
                        alpha = e_score
                elif e_flag == 2:
                    if e_score < beta:
                        # Tighten beta
                        beta = e_score
                if alpha >= beta:
                    # Alpha beta pruning cutoff, node pruned
                    return e_score


        # Alpha-beta checks done
        moves = self._gen_moves_bb(bb, reserves, player)

        # MOves is empty (no more legal moces) -> no more valid moves from this position, end search
        if not moves:
            return -(self.WIN_SCORE - ply_from_root)


        # Check the move from the previous depth (if it was in the TT)-> previously best move: try first
        if tt_move is not None and tt_move in moves:
            index = moves.index(tt_move)
            if index != 0:
                moves.insert(0, moves.pop(index))


        best_score = -float('inf')
        best_move = None

        # Iterate through all valid moves and score, update alpha, beta. Try move then score and undo: mutates
        # bitboard and reserves in place, avoid copy overhead
        for mv in moves:
            apply_move(bb, reserves, player, mv)
            score = -self._negamax(bb, reserves, opponent, depth - 1, -beta, -alpha, ply_from_root + 1)
            undo_move(bb, reserves, player, mv)

            if score > best_score:
                best_score = score
                best_move = mv
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break


        # Determine what the bound flag is
        if best_score <= orig_alpha:
            flag = 2                # Upper bound: no move beat parent's alpha
            store_move = None
        elif best_score >= beta:
            flag = 1                # Lower bound: beta cutoff
            store_move = best_move
        else:
            flag = 0                # Exact: best_score is exact minimax value
            store_move = best_move

        # Check if the result of current search forces a win or loss for the player (give a disproportionally small
        # or large score accordingly
        store_score = best_score
        if store_score >= self.WIN_SCORE - MAX_PLIES:
            store_score += ply_from_root
        elif store_score <= -(self.WIN_SCORE - MAX_PLIES):
            store_score -= ply_from_root

        # Light mem check on size of the TT
        if len(self.tt) > 900000:
            self.tt.clear()
        self.tt[key] = (depth, store_score, flag, store_move)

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
        safety_margin = 0.15
        self.deadline = start + STEP_TIME_LIMIT - safety_margin
        soft_deadline = start + 0.5 * (STEP_TIME_LIMIT - safety_margin)
        self.nodes_visited = 0

        bb, reserves, self.obs = encode_state(board, reserves)
        # On first call, gather playable lines for this board
        if self.playable_lines is None:
            self._init_playable_lines(self.obs)


        # Update moves every step, shortcut if only one valid move
        moves = self._gen_moves_bb(bb, reserves, player)
        if len(moves) == 1:
            return decode_move(moves[0])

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
                    apply_move(bb, reserves, player, mv)

                    # Call to search algo
                    score = -self._negamax(bb, reserves, opponent, depth - 1, -beta, -alpha, 1)

                    undo_move(bb, reserves, player, mv)

                    # Updates
                    if score > alpha:
                        alpha = score
                        this_depth_best = mv

                if this_depth_best is not None:
                    best_move = this_depth_best

                if alpha >= self.WIN_SCORE - MAX_PLIES:
                    break

        # Handle exception thrown by algo
        except SearchTimeout:
            pass

        # Decode move to Move obj type before return
        return decode_move(best_move)
