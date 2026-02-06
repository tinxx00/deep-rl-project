#!/usr/bin/env python3
"""Script de lancement rapide pour la GUI"""
import sys
import os

# Ajouter le répertoire du projet au path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui.game_viewer import main

if __name__ == "__main__":
    main()
