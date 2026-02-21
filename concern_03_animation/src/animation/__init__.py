"""
AI-driven character animation from ball trajectory.

Subscribes to ball position/velocity from Concern 2 (ZMQ),
runs trajectory preprocessing and neural motion synthesis (PFNN/MANN),
publishes skeleton poses for Unity runtime.
"""
