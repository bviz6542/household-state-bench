"""Manual main-only alias for one model-free V2 static geometry qualification.

The shared parent owns GPU0 for its whole child lifetime. This explicit mode
cannot run personal care, transports, model inference or a full reference.
"""
from launch_hygiene_v2_reference import main

if __name__=='__main__':
    main(geometry_survey=True)
