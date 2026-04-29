class Position:
    """
    Handles poker positions for 2-9 players with standard NLHE blind rules.

    HU (2 players): button = SB, other = BB.
    Multiway (3+):  SB = (button+1) % N, BB = (button+2) % N.
    """

    POSITIONS = ["SB", "BB"]

    def __init__(self, num_players: int = 2):
        self.num_players = num_players
        self.button = 0

    def blind_positions(self):
        if self.num_players == 2:
            sb = self.button
            bb = (self.button + 1) % self.num_players
        else:
            sb = (self.button + 1) % self.num_players
            bb = (self.button + 2) % self.num_players
        return sb, bb

    def get_position(self, player):
        sb, bb = self.blind_positions()
        if player == sb:
            return "SB"
        if player == bb:
            return "BB"
        if player == self.button:
            return "BTN"
        return "MP"

    def switch_button(self):
        self.button = (self.button + 1) % self.num_players
