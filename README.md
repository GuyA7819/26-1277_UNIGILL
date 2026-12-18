# 25-1277 — Détection automatique des bernaches et des canards dans des images RVB acquises par drone à l’aide de méthodes de vision par ordinateur

## Description du projet

Ce projet vise à développer une approche de vision par ordinateur en deux étapes complémentaires. Dans un premier temps, le modèle Segment Anything Model (SAM) est utilisé pour segmenter les bernaches et les canards à partir d’images RVB acquises par drone, en s’appuyant sur des points de référence générés par photo-interprétation.

Dans un second temps, les résultats de segmentation obtenus serviront à constituer des données d’entraînement pour le modèle YOLO (You Only Look Once), dans le but de développer un pipeline de détection automatique des bernaches et des canards dans les images acquises par drone.
