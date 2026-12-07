import os
import re
import csv
import math
import time
import copy
import pandas as pd
import matplotlib.pyplot as plt

from itertools import combinations
from collections import defaultdict, deque
from ortools.linear_solver import pywraplp


def creer_solveur_ortools(nom_prefere="SCIP"):
    """
    Crée un solveur OR-Tools MIP.
    Essaie SCIP d'abord, puis CBC si SCIP n'est pas disponible.
    """
    solveur = pywraplp.Solver.CreateSolver(nom_prefere)
    if solveur is None and nom_prefere != "CBC":
        solveur = pywraplp.Solver.CreateSolver("CBC")
    if solveur is None:
        raise RuntimeError("Impossible de créer un solveur OR-Tools (SCIP/CBC).")
    return solveur


# ==================================================================================================
# 1) LECTURE ET PREPARATION DES INSTANCES
# ==================================================================================================

def calculer_force_ordre(nombre_taches, precedences):
    if nombre_taches <= 1:
        return 0.0

    successeurs = defaultdict(list)
    degres_entrants = {i: 0 for i in range(1, nombre_taches + 1)}

    for i, j in precedences:
        successeurs[i].append(j)
        degres_entrants[j] += 1

    file = deque(i for i in range(1, nombre_taches + 1) if degres_entrants[i] == 0)
    ordre_topologique = []

    while file:
        u = file.popleft()
        ordre_topologique.append(u)
        for v in successeurs[u]:
            degres_entrants[v] -= 1
            if degres_entrants[v] == 0:
                file.append(v)

    if len(ordre_topologique) != nombre_taches:
        raise ValueError("Cycle détecté dans les précédences.")

    descendants = {i: set() for i in range(1, nombre_taches + 1)}
    for u in reversed(ordre_topologique):
        for v in successeurs[u]:
            descendants[u].add(v)
            descendants[u].update(descendants[v])

    nb_paires_precedences = sum(len(descendants[i]) for i in range(1, nombre_taches + 1))
    nb_paires_max = nombre_taches * (nombre_taches - 1) / 2

    return nb_paires_precedences / nb_paires_max


def lire_instance_format2_vers_structure_format1(chemin_fichier):
    instance = {
        "name": os.path.splitext(os.path.basename(chemin_fichier))[0],
        "n": 0, "m": 0, "cycle_time": 0, "order_strength": 0.0,
        "times": [], "precedence": [], "power": []
    }

    if not os.path.exists(chemin_fichier):
        raise FileNotFoundError(f"Fichier introuvable : {chemin_fichier}")

    with open(chemin_fichier, "r", encoding="utf-8") as f:
        lignes = [ligne.strip() for ligne in f if ligne.strip()]

    if not lignes:
        raise ValueError("Le fichier est vide.")

    entete = lignes[0].split()
    if len(entete) != 4:
        raise ValueError("La première ligne doit contenir exactement : m c n L")

    m, c, n, L = map(int, entete)
    instance["m"] = m
    instance["cycle_time"] = c
    instance["n"] = n

    index = 1
    for _ in range(n):
        if index >= len(lignes):
            raise ValueError("Fichier incomplet : lignes de tâches manquantes.")
        morceaux = lignes[index].split()
        if len(morceaux) != 2:
            raise ValueError(f"Ligne tâche invalide : '{lignes[index]}'")
        duree, puissance = map(int, morceaux)
        instance["times"].append(duree)
        instance["power"].append(puissance)
        index += 1

    motif = re.compile(r"^\s*(\d+)\s*=>\s*(\d+)\s*$")
    for _ in range(L):
        if index >= len(lignes):
            raise ValueError("Fichier incomplet : lignes de précédence manquantes.")
        match = motif.match(lignes[index])
        if not match:
            raise ValueError(f"Ligne de précédence invalide : '{lignes[index]}'")
        pred, succ = int(match.group(1)), int(match.group(2))
        instance["precedence"].append((pred, succ))
        index += 1

    instance["order_strength"] = calculer_force_ordre(instance["n"], instance["precedence"])
    return instance


def charger_toutes_les_instances_txt_repertoire_courant():
    instances = []
    for nom_fichier in sorted(os.listdir(".")):
        if os.path.isfile(nom_fichier) and nom_fichier.lower().endswith(".txt"):
            instances.append(lire_instance_format2_vers_structure_format1(nom_fichier))
    return instances


def creer_instance_cycle_augmente(instance, ratio=1.3):
    nouvelle_instance = copy.deepcopy(instance)
    nouvelle_instance["name"] = f"{instance['name']}_plus30"
    nouvelle_instance["cycle_time"] = math.ceil(instance["cycle_time"] * ratio)
    return nouvelle_instance


def sauvegarder_instance_format1(instance, dossier_sortie="instances_format1"):
    os.makedirs(dossier_sortie, exist_ok=True)
    chemin_sortie = os.path.join(dossier_sortie, f"{instance['name']}.alb")

    with open(chemin_sortie, "w", encoding="utf-8") as f:
        f.write("<number of tasks>\n")
        f.write(f"{instance['n']}\n\n")
        f.write("<cycle time>\n")
        f.write(f"{instance['cycle_time']}\n\n")
        f.write("<order strength>\n")
        f.write(f"{instance['order_strength']:.6f}\n\n")
        f.write("<task times>\n")
        for i, duree in enumerate(instance["times"], start=1):
            f.write(f"{i} {duree}\n")
        f.write("\n<precedence relations>\n")
        for pred, succ in instance["precedence"]:
            f.write(f"{pred},{succ}\n")
        f.write("\n<end>\n")

    return chemin_sortie


def sauvegarder_lot_instances_format1(instances, dossier_sortie="instances_format1"):
    return [sauvegarder_instance_format1(inst, dossier_sortie) for inst in instances]


# ==================================================================================================
# 2) OUTILS DE MANIPULATION DES INSTANCES
# ==================================================================================================

def liste_taches(instance):
    return list(range(1, instance["n"] + 1))


def duree_tache(instance, tache):
    return instance["times"][tache - 1]


def puissance_tache(instance, tache):
    return instance["power"][tache - 1]


def tri_topologique_sous_ensemble(instance, sous_ensemble_taches):
    sous_ensemble = set(sous_ensemble_taches)
    successeurs = defaultdict(list)
    degres_entrants = {i: 0 for i in sous_ensemble}

    for u, v in instance["precedence"]:
        if u in sous_ensemble and v in sous_ensemble:
            successeurs[u].append(v)
            degres_entrants[v] += 1

    file = deque(sorted(i for i in sous_ensemble if degres_entrants[i] == 0))
    ordre = []

    while file:
        u = file.popleft()
        ordre.append(u)
        for v in sorted(successeurs[u]):
            degres_entrants[v] -= 1
            if degres_entrants[v] == 0:
                file.append(v)

    if len(ordre) != len(sous_ensemble):
        raise ValueError("Cycle détecté dans les précédences du sous-ensemble.")
    return ordre


def ordonnancer_au_plus_tot_depuis_affectation(instance, taches_par_poste):
    debuts = {}
    ordres_postes = {}

    for poste in sorted(taches_par_poste):
        ordre = tri_topologique_sous_ensemble(instance, taches_par_poste[poste])
        ordres_postes[poste] = ordre
        temps_courant = 0
        for tache in ordre:
            debuts[tache] = temps_courant
            temps_courant += duree_tache(instance, tache)

        if temps_courant > instance["cycle_time"]:
            raise ValueError(f"Le poste {poste} dépasse le cycle time ({temps_courant} > {instance['cycle_time']}).")

    return debuts, ordres_postes


def calculer_profil_puissance(instance, debuts):
    c = instance["cycle_time"]
    profil = []
    for temps in range(c):
        total = sum(
            puissance_tache(instance, tache)
            for tache in liste_taches(instance)
            if debuts[tache] <= temps < debuts[tache] + duree_tache(instance, tache)
        )
        profil.append(total)
    return profil


def calculer_pic_puissance(instance, debuts):
    profil = calculer_profil_puissance(instance, debuts)
    pic = max(profil) if profil else 0
    return pic, profil


# ==================================================================================================
# 3) MODELES DE RESOLUTION : HEURISTIQUE & EXACT (OR-TOOLS)
# ==================================================================================================

def resoudre_modele_reduit_affectation(instance, afficher_log=False):
    if instance["m"] is None:
        raise ValueError("instance['m'] doit être défini.")

    O = liste_taches(instance)
    M = list(range(1, instance["m"] + 1))
    c = instance["cycle_time"]

    solveur = creer_solveur_ortools("SCIP")
    if afficher_log:
        solveur.EnableOutput()

    X = {(j, k): solveur.BoolVar(f"X_{j}_{k}") for j in O for k in M}
    solveur.Minimize(0)

    for j in O:
        solveur.Add(sum(X[j, k] for k in M) == 1)
    for k in M:
        solveur.Add(sum(duree_tache(instance, j) * X[j, k] for j in O) <= c)
    for i, j in instance["precedence"]:
        for k in M:
            solveur.Add(X[j, k] <= sum(X[i, h] for h in M if h <= k))

    debut = time.perf_counter()
    statut = solveur.Solve()
    temps_resolution = time.perf_counter() - debut

    statuts_acceptes = {
        pywraplp.Solver.OPTIMAL: "Optimal",
        pywraplp.Solver.FEASIBLE: "Feasible",
    }

    if statut not in statuts_acceptes:
        return {
            "methode": "modele_reduit", "status": f"Status_{statut}",
            "temps_resolution": temps_resolution, "affectation": None
        }

    affectation = {k: [j for j in O if X[j, k].solution_value() > 0.5] for k in M}

    return {
        "methode": "modele_reduit", "status": statuts_acceptes[statut],
        "temps_resolution": temps_resolution, "affectation": affectation
    }


def resoudre_heuristique_reference(instance, afficher_log=False):
    solution_reduite = resoudre_modele_reduit_affectation(instance, afficher_log=afficher_log)

    if solution_reduite["affectation"] is None:
        return {
            "methode": "heuristique", "status": solution_reduite["status"],
            "temps_resolution": solution_reduite["temps_resolution"],
            "affectation": None, "ordre_postes": None, "debuts": None,
            "profil_puissance": None, "pic_puissance": None
        }

    debuts, ordre_postes = ordonnancer_au_plus_tot_depuis_affectation(instance, solution_reduite["affectation"])
    pic, profil = calculer_pic_puissance(instance, debuts)

    return {
        "methode": "heuristique", "status": solution_reduite["status"],
        "temps_resolution": solution_reduite["temps_resolution"],
        "affectation": solution_reduite["affectation"], "ordre_postes": ordre_postes,
        "debuts": debuts, "profil_puissance": profil, "pic_puissance": pic
    }


def resoudre_modele_exact_salb3pm(instance, limite_temps=None, afficher_log=False):
    if instance["m"] is None:
        raise ValueError("instance['m'] doit être défini.")

    O = liste_taches(instance)
    M = list(range(1, instance["m"] + 1))
    c = instance["cycle_time"]
    T = list(range(c))
    Ti = {i: list(range(c - duree_tache(instance, i) + 1)) for i in O}

    solveur = creer_solveur_ortools("SCIP")
    if limite_temps is not None:
        solveur.SetTimeLimit(int(limite_temps * 1000))
    if afficher_log:
        solveur.EnableOutput()

    X = {(i, k): solveur.BoolVar(f"X_{i}_{k}") for i in O for k in M}
    S = {(i, t): solveur.BoolVar(f"S_{i}_{t}") for i in O for t in Ti[i]}

    borne_sup_wmax = sum(puissance_tache(instance, j) for j in O)
    Wmax = solveur.IntVar(0, borne_sup_wmax, "Wmax")

    solveur.Minimize(Wmax)

    for j in O:
        solveur.Add(sum(X[j, k] for k in M) == 1)
    for k in M:
        solveur.Add(sum(duree_tache(instance, j) * X[j, k] for j in O) <= c)
    for i, j in instance["precedence"]:
        for k in M:
            solveur.Add(X[j, k] <= sum(X[i, h] for h in M if h <= k))
    for j in O:
        solveur.Add(sum(S[j, t] for t in Ti[j]) == 1)

    for i, j in instance["precedence"]:
        ti = duree_tache(instance, i)
        for k in M:
            for t in Ti[j]:
                solveur.Add(S[j, t] <= sum(S[i, tau] for tau in Ti[i] if tau <= t - ti) + 2 - X[i, k] - X[j, k])

    for i, j in combinations(O, 2):
        ti, tj = duree_tache(instance, i), duree_tache(instance, j)
        for k in M:
            for t in T:
                i_en_cours = sum(S[i, tau] for tau in Ti[i] if t - ti + 1 <= tau <= t)
                j_en_cours = sum(S[j, tau] for tau in Ti[j] if t - tj + 1 <= tau <= t)
                solveur.Add(X[i, k] + X[j, k] + i_en_cours + j_en_cours <= 3)

    for t in T:
        solveur.Add(
            sum(
                puissance_tache(instance, j) * sum(
                    S[j, tau] for tau in Ti[j] if t - duree_tache(instance, j) + 1 <= tau <= t)
                for j in O
            ) <= Wmax
        )

    debut = time.perf_counter()
    statut = solveur.Solve()
    temps_resolution = time.perf_counter() - debut

    statuts_acceptes = {
        pywraplp.Solver.OPTIMAL: "Optimal",
        pywraplp.Solver.FEASIBLE: "Feasible",
    }

    if statut not in statuts_acceptes:
        return {
            "methode": "exact", "status": f"Status_{statut}",
            "temps_resolution": temps_resolution, "affectation": None,
            "debuts": None, "profil_puissance": None, "pic_puissance": None
        }

    affectation = {k: [] for k in M}
    debuts = {}

    for j in O:
        for k in M:
            if X[j, k].solution_value() > 0.5:
                affectation[k].append(j)
        for t in Ti[j]:
            if S[j, t].solution_value() > 0.5:
                debuts[j] = t

    pic, profil = calculer_pic_puissance(instance, debuts)

    return {
        "methode": "exact", "status": statuts_acceptes[statut],
        "temps_resolution": temps_resolution, "affectation": affectation,
        "debuts": debuts, "profil_puissance": profil,
        "pic_puissance": int(round(Wmax.solution_value())) if Wmax.solution_value() is not None else pic
    }


# ==================================================================================================
# 4) CAMPAGNE EXPERIMENTALE & EXPORT
# ==================================================================================================

def comparer_heuristique_et_exact(instance, limite_temps=120, afficher_log=False):
    solution_heuristique = resoudre_heuristique_reference(instance, afficher_log=afficher_log)
    solution_exacte = resoudre_modele_exact_salb3pm(instance, limite_temps=limite_temps, afficher_log=afficher_log)

    resultat = {
        "instance": instance["name"], "n": instance["n"], "m": instance["m"], "cycle_time": instance["cycle_time"],
        "heur_status": solution_heuristique["status"], "heur_temps": round(solution_heuristique["temps_resolution"], 6),
        "heur_pic": solution_heuristique["pic_puissance"], "exact_status": solution_exacte["status"],
        "exact_temps": round(solution_exacte["temps_resolution"], 6), "exact_pic": solution_exacte["pic_puissance"],
        "gain_absolu": None, "gain_pourcent": None
    }

    if solution_heuristique["pic_puissance"] is not None and solution_exacte["pic_puissance"] is not None:
        resultat["gain_absolu"] = solution_heuristique["pic_puissance"] - solution_exacte["pic_puissance"]
        if solution_heuristique["pic_puissance"] > 0:
            resultat["gain_pourcent"] = round(100 * resultat["gain_absolu"] / solution_heuristique["pic_puissance"], 2)

    return resultat, solution_heuristique, solution_exacte


def exporter_resultats_csv(resultats, chemin_csv="resultats_salb3pm.csv"):
    if not resultats:
        return
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultats[0].keys()))
        writer.writeheader()
        writer.writerows(resultats)


def lancer_campagne_experimentale_repertoire_courant(limite_temps=120, sauvegarder_format1=True,
                                                     afficher_log_solveur=False):
    instances = charger_toutes_les_instances_txt_repertoire_courant()
    if not instances:
        print("Aucun fichier .txt trouvé dans le répertoire courant.")
        return []

    if sauvegarder_format1:
        sauvegarder_lot_instances_format1(instances, dossier_sortie="instances_format1")

    resultats = []
    for instance in instances:
        print(f"\n===== Instance originale : {instance['name']} =====")
        res_orig, _, _ = comparer_heuristique_et_exact(instance, limite_temps, afficher_log_solveur)
        res_orig["variante"] = "original"
        resultats.append(res_orig)

        instance_plus30 = creer_instance_cycle_augmente(instance, ratio=1.3)
        if sauvegarder_format1:
            sauvegarder_instance_format1(instance_plus30, dossier_sortie="instances_format1")

        print(f"===== Instance +30% : {instance_plus30['name']} =====")
        res_plus30, _, _ = comparer_heuristique_et_exact(instance_plus30, limite_temps, afficher_log_solveur)
        res_plus30["variante"] = "plus30"
        resultats.append(res_plus30)

    return resultats


# ==================================================================================================
# 5) VISUALISATION ET GRAPHIQUES
# ==================================================================================================

def charger_deux_csv(fichier_original="original.csv", fichier_plus30="30_pourcent.csv"):
    df_original = pd.read_csv(fichier_original)
    df_plus30 = pd.read_csv(fichier_plus30)
    df_original["variante"], df_plus30["variante"] = "original", "plus30"
    df_original["instance_base"] = df_original["instance"]
    df_plus30["instance_base"] = df_plus30["instance"].str.replace("_plus30", "", regex=False)

    df = pd.concat([df_original, df_plus30], ignore_index=True)
    for col in ["n", "m", "cycle_time", "heur_temps", "heur_pic", "exact_temps", "exact_pic", "gain_absolu",
                "gain_pourcent"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, df_original, df_plus30


def graphe_gain_original_vs_plus30(df):
    pivot = df.pivot(index="instance_base", columns="variante", values="gain_pourcent").sort_index()
    ax = pivot.plot(kind="bar", figsize=(12, 6))
    ax.set_title("Gain (%) : original vs +30%")
    ax.set_xlabel("Instance")
    ax.set_ylabel("Gain (%)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


def graphe_heur_vs_exact_original(df_original):
    x = range(len(df_original))
    plt.figure(figsize=(12, 6))
    plt.bar([i - 0.175 for i in x], df_original["heur_pic"], width=0.35, label="Heuristique")
    plt.bar([i + 0.175 for i in x], df_original["exact_pic"], width=0.35, label="Exact")
    plt.title("Pic heuristique vs pic exact (original)")
    plt.xticks(list(x), df_original["instance"], rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.show()


def graphe_heur_vs_exact_plus30(df_plus30):
    x = range(len(df_plus30))
    plt.figure(figsize=(12, 6))
    plt.bar([i - 0.175 for i in x], df_plus30["heur_pic"], width=0.35, label="Heuristique")
    plt.bar([i + 0.175 for i in x], df_plus30["exact_pic"], width=0.35, label="Exact")
    plt.title("Pic heuristique vs pic exact (+30%)")
    plt.xticks(list(x), df_plus30["instance"], rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.show()


def graphe_exact_original_vs_plus30(df):
    pivot = df.pivot(index="instance_base", columns="variante", values="exact_pic").sort_index()
    ax = pivot.plot(kind="bar", figsize=(12, 6))
    ax.set_title("Pic exact : original vs +30%")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


def graphe_gain_absolu_vs_cycle_time(df):
    plt.figure(figsize=(10, 6))
    for var in ["original", "plus30"]:
        sous_df = df[df["variante"] == var]
        plt.scatter(sous_df["cycle_time"], sous_df["gain_absolu"], label=var)
    plt.title("Gain absolu vs cycle time")
    plt.legend()
    plt.show()


def graphe_gain_vs_m(df):
    plt.figure(figsize=(10, 6))
    for var in ["original", "plus30"]:
        sous_df = df[df["variante"] == var]
        plt.scatter(sous_df["m"], sous_df["gain_pourcent"], label=var)
    plt.title("Gain (%) vs nombre de postes m")
    plt.legend()
    plt.show()


def graphe_gain_vs_n(df):
    plt.figure(figsize=(10, 6))
    for var in ["original", "plus30"]:
        sous_df = df[df["variante"] == var]
        plt.scatter(sous_df["n"], sous_df["gain_pourcent"], label=var)
    plt.title("Gain (%) vs nombre de tâches n")
    plt.legend()
    plt.show()


def graphe_temps_exact(df):
    plt.figure(figsize=(14, 6))
    plt.bar(df["instance"], df["exact_temps"])
    plt.title("Temps exact par instance")
    plt.yscale("log")
    plt.xticks(rotation=60, ha="right")
    plt.show()


def graphe_temps_heur_vs_exact(df):
    x = range(len(df))
    plt.figure(figsize=(14, 6))
    plt.bar([i - 0.175 for i in x], df["heur_temps"], width=0.35, label="Heuristique")
    plt.bar([i + 0.175 for i in x], df["exact_temps"], width=0.35, label="Exact")
    plt.title("Temps heuristique vs exact")
    plt.yscale("log")
    plt.xticks(list(x), df["instance"], rotation=60, ha="right")
    plt.legend()
    plt.show()


def graphe_gain_vs_temps_exact(df):
    plt.figure(figsize=(10, 6))
    for var in ["original", "plus30"]:
        sous_df = df[df["variante"] == var]
        plt.scatter(sous_df["exact_temps"], sous_df["gain_pourcent"], label=var)
    plt.title("Gain (%) vs temps exact")
    plt.xscale("log")
    plt.legend()
    plt.show()


def afficher_tous_les_graphes():
    df, df_original, df_plus30 = charger_deux_csv("original.csv", "30_pourcent.csv")
    graphe_gain_original_vs_plus30(df)
    graphe_heur_vs_exact_original(df_original)
    graphe_heur_vs_exact_plus30(df_plus30)
    graphe_exact_original_vs_plus30(df)
    graphe_gain_absolu_vs_cycle_time(df)
    graphe_gain_vs_m(df)
    graphe_gain_vs_n(df)
    graphe_temps_exact(df)
    graphe_temps_heur_vs_exact(df)
    graphe_gain_vs_temps_exact(df)


def construire_table_solution(instance, solution):
    if solution is None or solution.get("affectation") is None or solution.get("debuts") is None:
        return []
    poste_de_tache = {tache: poste for poste, taches in solution["affectation"].items() for tache in taches}
    return [{
        "tache": t, "poste": poste_de_tache.get(t), "debut": solution["debuts"].get(t),
        "duree": duree_tache(instance, t), "puissance": puissance_tache(instance, t),
        "fin": solution["debuts"].get(t) + duree_tache(instance, t) if solution["debuts"].get(t) is not None else None
    } for t in sorted(liste_taches(instance))]


def afficher_table_solution(instance, solution, titre="Solution"):
    table = construire_table_solution(instance, solution)
    print(f"\n{'=' * 90}\n{titre}\nInstance : {instance['name']}")
    print(f"{'Tâche':<8}{'Poste':<8}{'Début':<8}{'Durée':<8}{'Puissance':<12}{'Fin':<8}\n{'-' * 90}")
    for l in table:
        print(f"{l['tache']:<8}{l['poste']:<8}{l['debut']:<8}{l['duree']:<8}{l['puissance']:<12}{l['fin']:<8}")


def construire_matrice_solution(instance, solution):
    if solution is None or solution.get("affectation") is None or solution.get("debuts") is None:
        return None
    m, c = instance["m"], instance["cycle_time"]
    poste_de_tache = {tache: poste for poste, taches in solution["affectation"].items() for tache in taches}
    matrice = [[0] * c for _ in range(m)]
    for tache in liste_taches(instance):
        poste, debut, duree = poste_de_tache[tache], solution["debuts"][tache], duree_tache(instance, tache)
        for t in range(debut, debut + duree):
            matrice[poste - 1][t] = tache
    return matrice


def afficher_matrice_solution(instance, solution, titre="Matrice solution"):
    matrice = construire_matrice_solution(instance, solution)
    if matrice is None:
        return print("Aucune matrice à afficher.")
    c = instance["cycle_time"]
    print(f"\n{'=' * 90}\n{titre}\nInstance : {instance['name']}")
    entete = "Poste\\t | " + " ".join(f"{t:>3}" for t in range(c))
    print(entete + "\n" + "-" * len(entete))
    for i, ligne in enumerate(matrice, start=1):
        print(f"Poste {i:>2} | " + " ".join(f"{val:>3}" for val in ligne))


def tracer_solution_sur_ax(ax, instance, solution, titre="Solution"):
    if solution is None or solution.get("affectation") is None or solution.get("debuts") is None:
        ax.set_title(f"{titre} - aucune solution")
        ax.axis("off")
        return

    m, c = instance["m"], instance["cycle_time"]
    poste_de_tache = {tache: poste for poste, taches in solution["affectation"].items() for tache in taches}

    for tache in liste_taches(instance):
        poste, debut, duree, puissance = poste_de_tache[tache], solution["debuts"][tache], duree_tache(instance,
                                                                                                       tache), puissance_tache(
            instance, tache)
        y = m - poste + 1
        ax.barh(y=y, width=duree, left=debut, height=0.7, edgecolor="black", alpha=0.85)
        ax.text(x=debut + duree / 2, y=y, s=f"T{tache}\nP={puissance}", ha="center", va="center", fontsize=8)

    ax.set_title(f"{titre} - {instance['name']}")
    ax.set_xlabel("Temps")
    ax.set_ylabel("Poste")
    ax.set_xlim(0, c)
    ax.set_xticks(range(0, c + 1))
    ax.set_yticks(range(1, m + 1))
    ax.set_yticklabels([f"Poste {m - y + 1}" for y in range(1, m + 1)])
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    profil, pic = solution.get("profil_puissance"), solution.get("pic_puissance")
    if profil:
        ax2 = ax.twinx()
        x_vals = list(range(c + 1))
        y_vals = profil + [profil[-1]]
        ax2.step(x_vals, y_vals, where='post', color='red', linewidth=2.5, alpha=0.8, label='Conso. globale')
        if pic is not None:
            ax2.axhline(y=pic, color='darkred', linestyle='--', linewidth=1.5, alpha=0.9, label=f'Pic = {pic}')
        ax2.set_ylabel("Puissance totale", color='darkred', fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='darkred')
        ax2.set_ylim(0, max(y_vals) * 1.2)
        ax2.legend(loc='upper right', fontsize=8)


def tracer_comparaison_heuristique_exacte(instance, sol_h, sol_e):
    fig, axes = plt.subplots(2, 1, figsize=(12, max(6, instance["m"] * 1.4)), sharex=True)
    tracer_solution_sur_ax(axes[0], instance, sol_h, titre="Solution heuristique")
    tracer_solution_sur_ax(axes[1], instance, sol_e, titre="Solution exacte")
    fig.suptitle(f"Comparaison des solutions - {instance['name']}", fontsize=14)
    plt.tight_layout()
    plt.show()


def Visualiser():
    instances = ["bowman1", "jackson1", "jackson2", "jaeschke1", "jaeschke2", "mansoor1", "mertens1", "mertens2"]
    for nom in instances:
        print(f"\n==============================\nINSTANCE : {nom}\n==============================")
        instance = lire_instance_format2_vers_structure_format1(nom + ".txt")

        sol_h = resoudre_heuristique_reference(instance, afficher_log=False)
        afficher_table_solution(instance, sol_h, titre=f"Solution heuristique - {nom}")
        afficher_matrice_solution(instance, sol_h, titre=f"Matrice heuristique - {nom}")

        sol_e = resoudre_modele_exact_salb3pm(instance, limite_temps=3600, afficher_log=False)
        afficher_table_solution(instance, sol_e, titre=f"Solution exacte - {nom}")
        afficher_matrice_solution(instance, sol_e, titre=f"Matrice exacte - {nom}")

        tracer_comparaison_heuristique_exacte(instance, sol_h, sol_e)


# ==================================================================================================
# 6) POINT D'ENTREE
# ==================================================================================================
if __name__ == "__main__":
    # --- WORKFLOW DE BASE (Décommenter pour exécuter) --- #REMARQUE : si l execution est trop longue, commenter ce bloc et passer directement à la visualisation
    #Cette section permet de produire des graphiques ainsi qu'un fichier csv nécessaire à l'analyse des resultats
    resultats = lancer_campagne_experimentale_repertoire_courant(
        limite_temps=3600,           # ou 120/300 pour un test plus rapide
        sauvegarder_format1=True,
        afficher_log_solveur=False   # mets True si tu veux voir les logs SCIP
    )
    exporter_resultats_csv(resultats, chemin_csv="resultats_salb3pm.csv")
    print("\nCampagne terminée.\nRésultats CSV : resultats_salb3pm.csv\nInstances converties : dossier instances_format1/")
    afficher_tous_les_graphes()

    # --- VISUALISER QUELQUES INSTANCES POUR VERIFIER LES SOLUTIONS (Décommenter pour exécuter une seule) ---
    # instance = lire_instance_format2_vers_structure_format1("bowman1.txt")
    # sol_h = resoudre_heuristique_reference(instance, afficher_log=False)
    # afficher_table_solution(instance, sol_h, titre="Solution heuristique")
    # afficher_matrice_solution(instance, sol_h, titre="Matrice heuristique")
    # sol_e = resoudre_modele_exact_salb3pm(instance, limite_temps=3600, afficher_log=False)
    # afficher_table_solution(instance, sol_e, titre="Solution exacte")
    # afficher_matrice_solution(instance, sol_e, titre="Matrice exacte")

    # --- VISUALISATION AUTOMATIQUE SUR LA LISTE INTEGREE ---
    Visualiser()