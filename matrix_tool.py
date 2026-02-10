"""
QSkill Internship - Task 3 (Slab 1)
Matrix Operations Tool using Python & NumPy
Supports: Addition, Subtraction, Multiplication,
          Transpose, Determinant, Inverse, Eigenvalues
Interactive command-line interface with formatted output.
"""

import numpy as np

# ─────────────────────────────────────────────────────────
#  Display Helpers
# ─────────────────────────────────────────────────────────
BORDER = "═" * 56

def header(title: str):
    print(f"\n╔{BORDER}╗")
    print(f"║  {'QSkill – Matrix Operations Tool':^52}  ║")
    print(f"║  {title:^52}  ║")
    print(f"╚{BORDER}╝")


def box(title: str, content: str):
    print(f"\n  ┌── {title} {'─'*(max(0, 44-len(title)))}┐")
    for line in content.splitlines():
        print(f"  │  {line:<50}│")
    print(f"  └{'─'*54}┘")


def print_matrix(label: str, mat: np.ndarray):
    """Pretty-print a matrix with row/col decorations."""
    rows, cols = mat.shape
    col_w = max(8, max(len(f"{v:.3g}") for v in mat.flatten()) + 2)
    print(f"\n  ▶ {label}")
    print("  " + " ".join(f"{'Col'+str(j+1):>{col_w}}" for j in range(cols)))
    for i, row in enumerate(mat):
        vals = "  ".join(f"{v:{col_w}.4g}" for v in row)
        print(f"  Row{i+1}  {vals}")


def section(title: str):
    print(f"\n  {'─'*8}  {title}  {'─'*(40-len(title))}")


# ─────────────────────────────────────────────────────────
#  Input Helper
# ─────────────────────────────────────────────────────────
def input_matrix(name: str) -> np.ndarray:
    """Interactively collect a matrix from the user."""
    print(f"\n  ┌── Enter Matrix {name} ───────────────────────────┐")
    while True:
        try:
            rows = int(input("  │  Number of rows    : "))
            cols = int(input("  │  Number of columns : "))
            if rows < 1 or cols < 1:
                print("  │  ⚠  Dimensions must be ≥ 1. Try again.")
                continue
            break
        except ValueError:
            print("  │  ⚠  Enter integers only.")

    print(f"  │  Enter values row by row (space-separated).")
    matrix = []
    for i in range(rows):
        while True:
            raw = input(f"  │  Row {i+1}: ").strip()
            vals = raw.split()
            if len(vals) != cols:
                print(f"  │  ⚠  Expected {cols} value(s). Got {len(vals)}.")
                continue
            try:
                matrix.append([float(v) for v in vals])
                break
            except ValueError:
                print("  │  ⚠  Enter numeric values only.")
    print("  └" + "─"*54 + "┘")
    return np.array(matrix, dtype=float)


# ─────────────────────────────────────────────────────────
#  Operations
# ─────────────────────────────────────────────────────────
def op_addition(A: np.ndarray, B: np.ndarray):
    section("ADDITION  (A + B)")
    if A.shape != B.shape:
        print("  ❌  Matrices must have the same dimensions for addition.")
        return
    C = A + B
    print_matrix("Result  A + B", C)
    print(f"\n  ℹ  Shape: {C.shape}")


def op_subtraction(A: np.ndarray, B: np.ndarray):
    section("SUBTRACTION  (A − B)")
    if A.shape != B.shape:
        print("  ❌  Matrices must have the same dimensions for subtraction.")
        return
    C = A - B
    print_matrix("Result  A − B", C)


def op_multiplication(A: np.ndarray, B: np.ndarray):
    section("MULTIPLICATION  (A × B)")
    if A.shape[1] != B.shape[0]:
        print(f"  ❌  Cannot multiply: cols(A)={A.shape[1]} ≠ rows(B)={B.shape[0]}")
        return
    C = A @ B
    print_matrix("Result  A × B", C)
    print(f"\n  ℹ  Output shape: {A.shape[0]}×{B.shape[1]}")


def op_transpose(A: np.ndarray):
    section("TRANSPOSE  (Aᵀ)")
    T = A.T
    print_matrix("Result  Aᵀ", T)
    print(f"\n  ℹ  Original {A.shape} → Transposed {T.shape}")


def op_determinant(A: np.ndarray):
    section("DETERMINANT  (|A|)")
    if A.shape[0] != A.shape[1]:
        print("  ❌  Determinant requires a square matrix.")
        return
    det = np.linalg.det(A)
    print(f"\n  |A|  =  {det:.6g}")
    if abs(det) < 1e-10:
        print("  ⚠  Determinant ≈ 0  → Matrix is SINGULAR (non-invertible).")
    else:
        print("  ✅  Matrix is NON-SINGULAR (invertible).")


def op_inverse(A: np.ndarray):
    section("INVERSE  (A⁻¹)")
    if A.shape[0] != A.shape[1]:
        print("  ❌  Inverse requires a square matrix.")
        return
    det = np.linalg.det(A)
    if abs(det) < 1e-10:
        print("  ❌  Matrix is singular; inverse does not exist.")
        return
    inv = np.linalg.inv(A)
    print_matrix("Result  A⁻¹", inv)
    print(f"\n  Verification  A × A⁻¹  ≈  I  ?")
    identity = A @ inv
    ok = np.allclose(identity, np.eye(A.shape[0]))
    print(f"  {'✅  Yes, product is Identity matrix.' if ok else '⚠  Minor floating-point deviation.'}")


def op_eigenvalues(A: np.ndarray):
    section("EIGENVALUES & EIGENVECTORS")
    if A.shape[0] != A.shape[1]:
        print("  ❌  Eigenvalues require a square matrix.")
        return
    vals, vecs = np.linalg.eig(A)
    print(f"\n  Eigenvalues:")
    for i, v in enumerate(vals):
        if np.iscomplex(v) and abs(v.imag) > 1e-10:
            print(f"    λ{i+1} = {v.real:.4g} + {v.imag:.4g}j")
        else:
            print(f"    λ{i+1} = {v.real:.6g}")
    print(f"\n  Eigenvectors (columns):")
    print_matrix("Eigenvectors", vecs.real)


def op_scalar(A: np.ndarray):
    section("SCALAR MULTIPLICATION  (k × A)")
    while True:
        try:
            k = float(input("  Enter scalar k: "))
            break
        except ValueError:
            print("  ⚠  Enter a numeric value.")
    C = k * A
    print_matrix(f"Result  {k} × A", C)


def op_trace(A: np.ndarray):
    section("TRACE  (sum of main diagonal)")
    if A.shape[0] != A.shape[1]:
        print("  ❌  Trace requires a square matrix.")
        return
    t = np.trace(A)
    print(f"\n  tr(A) = {t:.6g}")


def op_rank(A: np.ndarray):
    section("RANK")
    r = np.linalg.matrix_rank(A)
    print(f"\n  rank(A) = {r}")
    print(f"  Matrix size: {A.shape[0]}×{A.shape[1]}")
    if r == min(A.shape):
        print("  ✅  Matrix has FULL rank.")
    else:
        print("  ⚠  Matrix is RANK DEFICIENT.")


# ─────────────────────────────────────────────────────────
#  Main Menu
# ─────────────────────────────────────────────────────────
MENU_SINGLE = """
  ── Single-Matrix Operations ──────────────────────
  [1]  Transpose
  [2]  Determinant
  [3]  Inverse
  [4]  Eigenvalues & Eigenvectors
  [5]  Trace
  [6]  Rank
  [7]  Scalar Multiplication
"""

MENU_DUAL = """
  ── Two-Matrix Operations ─────────────────────────
  [8]  Addition   (A + B)
  [9]  Subtraction (A − B)
  [10] Multiplication (A × B)
"""

MENU_NAV = """
  ── Navigation ────────────────────────────────────
  [11] Enter new Matrix A
  [12] Enter new Matrix B
  [13] Show current matrices
  [0]  Exit
"""


def main():
    header("Interactive Matrix Calculator")

    A = None
    B = None

    print("\n  👋  Welcome! Start by entering Matrix A.")

    while True:
        # Prompt for matrices if not yet entered
        if A is None:
            print("\n  ── Matrix A not set. Please enter it first. ──")
            A = input_matrix("A")
            print_matrix("Matrix A", A)

        # Main menu
        print(MENU_SINGLE)
        print(MENU_DUAL)
        print(MENU_NAV)

        choice = input("  ▶ Enter option: ").strip()

        # ── Single-matrix ──
        if choice == "1":
            op_transpose(A)
        elif choice == "2":
            op_determinant(A)
        elif choice == "3":
            op_inverse(A)
        elif choice == "4":
            op_eigenvalues(A)
        elif choice == "5":
            op_trace(A)
        elif choice == "6":
            op_rank(A)
        elif choice == "7":
            op_scalar(A)

        # ── Dual-matrix ──
        elif choice in ("8", "9", "10"):
            if B is None:
                print("\n  ── Matrix B not set. Enter it now. ──")
                B = input_matrix("B")
                print_matrix("Matrix B", B)
            if choice == "8":
                op_addition(A, B)
            elif choice == "9":
                op_subtraction(A, B)
            elif choice == "10":
                op_multiplication(A, B)

        # ── Navigation ──
        elif choice == "11":
            A = input_matrix("A")
            print_matrix("Matrix A", A)
        elif choice == "12":
            B = input_matrix("B")
            print_matrix("Matrix B", B)
        elif choice == "13":
            if A is not None:
                print_matrix("Current Matrix A", A)
            else:
                print("  (Matrix A not set)")
            if B is not None:
                print_matrix("Current Matrix B", B)
            else:
                print("  (Matrix B not set)")
        elif choice == "0":
            print("\n  👋  Exiting Matrix Operations Tool. Goodbye!\n")
            break
        else:
            print("  ⚠  Invalid option. Please try again.")

        input("\n  ── Press Enter to continue ──")


if __name__ == "__main__":
    main()
