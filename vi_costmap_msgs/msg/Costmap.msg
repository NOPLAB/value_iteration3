# Static VIP costs. Row-major, beginning at the map origin.
# 0: no additional cost; 1..254: additional cost; 255: no entry.
std_msgs/Header header
nav_msgs/MapMetaData info
uint8[] data
