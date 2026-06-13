"""
Sistema inteligente de gestión documental y priorización de trámites municipales.

Proyecto académico para el curso Taller de Desarrollo de Aplicaciones con Machine Learning.

Ejecución:
    python generar_dataset.py
    python train_model.py
    python app.py

Luego abrir:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from functools import wraps
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    send_file,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from generar_dataset import generar_dataset
from train_model import entrenar_modelo

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "municipalidad_yau.db"
MODEL_PATH = BASE_DIR / "models" / "modelo_riesgo_tramites.pkl"
DATA_PATH = BASE_DIR / "data" / "tramites_historicos.csv"

app = Flask(__name__)
app.secret_key = "cambiar-esta-clave-en-produccion"

TIPOS_TRAMITE = [
    "Licencia de funcionamiento",
    "Permiso de construccion",
    "Constancia de posesion",
    "Certificado de residencia",
    "Reclamo ciudadano",
    "Acceso a informacion publica",
    "Pago de arbitrios",
    "Permiso para evento",
    "Renovacion de licencia de funcionamiento",
    "Autorizacion de anuncio publicitario",
    "Certificado de zonificacion",
    "Solicitud de inspeccion municipal",
    "Permiso de venta ambulante",
    "Registro de actividades comunales",
]

AREAS = [
    "Mesa de partes",
    "Desarrollo economico",
    "Obras privadas",
    "Catastro",
    "Atencion al ciudadano",
    "Asesoria legal",
    "Urbanismo",
    "Seguridad ciudadana",
    "Gestion ambiental",
]

CARGAS = ["Baja", "Media", "Alta"]
ESTADOS = ["Registrado", "En revision", "Derivado", "Observado", "Aprobado", "Rechazado", "Finalizado"]


def conectar_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def inicializar_db() -> None:
    """Crea las tablas principales si todavía no existen."""
    with conectar_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ciudadanos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dni TEXT NOT NULL UNIQUE,
                nombres TEXT NOT NULL,
                telefono TEXT,
                correo TEXT,
                direccion TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS usuarios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tramites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                codigo TEXT NOT NULL UNIQUE,
                ciudadano_id INTEGER NOT NULL,
                tipo_tramite TEXT NOT NULL,
                area TEXT NOT NULL,
                documentos_completos TEXT NOT NULL,
                num_derivaciones INTEGER NOT NULL,
                dias_transcurridos INTEGER NOT NULL,
                carga_area TEXT NOT NULL,
                riesgo_retraso TEXT NOT NULL,
                probabilidad REAL NOT NULL,
                prioridad TEXT NOT NULL,
                estado TEXT NOT NULL,
                observaciones TEXT,
                fecha_registro TEXT NOT NULL,
                FOREIGN KEY (ciudadano_id) REFERENCES ciudadanos(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS historial (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tramite_id INTEGER NOT NULL,
                estado_anterior TEXT,
                estado_nuevo TEXT NOT NULL,
                comentario TEXT,
                fecha TEXT NOT NULL,
                FOREIGN KEY (tramite_id) REFERENCES tramites(id)
            )
            """
        )
        usuarios = conn.execute("SELECT COUNT(*) AS total FROM usuarios").fetchone()["total"]
        if usuarios == 0:
            conn.execute(
                "INSERT INTO usuarios (username, password_hash, role) VALUES (?, ?, ?)"
                , ("admin", generate_password_hash("admin123"), "administrador")
            )
            conn.execute(
                "INSERT INTO usuarios (username, password_hash, role) VALUES (?, ?, ?)"
                , ("mesa", generate_password_hash("mesa123"), "mesa de partes")
            )
            conn.execute(
                "INSERT INTO usuarios (username, password_hash, role) VALUES (?, ?, ?)"
                , ("trabajador", generate_password_hash("trabajador123"), "trabajador")
            )
        conn.commit()


def asegurar_modelo():
    """Carga el modelo. Si no existe, crea dataset y entrena automáticamente."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generar_dataset().to_csv(DATA_PATH, index=False, encoding="utf-8")
    if not MODEL_PATH.exists():
        entrenar_modelo()
    return joblib.load(MODEL_PATH)


modelo_ml = None


@app.before_request
def cargar_usuario_actual():
    g.usuario = None
    usuario_id = session.get("usuario_id")
    if usuario_id is not None:
        with conectar_db() as conn:
            fila = conn.execute(
                "SELECT username, role FROM usuarios WHERE id = ?",
                (usuario_id,),
            ).fetchone()
            if fila:
                g.usuario = {"username": fila["username"], "role": fila["role"]}


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if g.usuario is None:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def role_required(*allowed_roles):
    def decorator(view):
        @wraps(view)
        def wrapped_view(*args, **kwargs):
            if g.usuario is None:
                return redirect(url_for("login"))
            if g.usuario["role"] not in allowed_roles:
                flash("No tiene permisos para acceder a esta sección.", "error")
                return redirect(url_for("index"))
            return view(*args, **kwargs)

        return wrapped_view

    return decorator


def obtener_modelo():
    global modelo_ml
    if modelo_ml is None:
        modelo_ml = asegurar_modelo()
    return modelo_ml


def predecir_riesgo(datos: dict[str, Any]) -> tuple[str, float]:
    """Predice el riesgo de retraso usando el modelo entrenado."""
    modelo = obtener_modelo()
    entrada = pd.DataFrame(
        [
            {
                "tipo_tramite": datos["tipo_tramite"],
                "area": datos["area"],
                "documentos_completos": datos["documentos_completos"],
                "num_derivaciones": int(datos["num_derivaciones"]),
                "dias_transcurridos": int(datos["dias_transcurridos"]),
                "carga_area": datos["carga_area"],
            }
        ]
    )

    riesgo = str(modelo.predict(entrada)[0])
    probabilidad = 0.0

    if hasattr(modelo, "predict_proba"):
        clases = list(modelo.classes_)
        probabilidades = modelo.predict_proba(entrada)[0]
        probabilidad = float(probabilidades[clases.index(riesgo)])

    return riesgo, probabilidad


def prioridad_desde_riesgo(riesgo: str) -> str:
    return {"Alto": "Alta", "Medio": "Media", "Bajo": "Baja"}.get(riesgo, "Media")


def crear_codigo_expediente() -> str:
    fecha = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"YAU-{fecha}"


@app.route("/")
@login_required
def index():
    q = request.args.get("q", "").strip()
    with conectar_db() as conn:
        if q:
            filtro = f"%{q}%"
            tramites = conn.execute(
                """
                SELECT t.*, c.dni, c.nombres
                FROM tramites t
                JOIN ciudadanos c ON c.id = t.ciudadano_id
                WHERE c.dni LIKE ? OR t.codigo LIKE ?
                ORDER BY t.id DESC
                """,
                (filtro, filtro),
            ).fetchall()
        else:
            tramites = conn.execute(
                """
                SELECT t.*, c.dni, c.nombres
                FROM tramites t
                JOIN ciudadanos c ON c.id = t.ciudadano_id
                ORDER BY t.id DESC
                """
            ).fetchall()
    return render_template("index.html", tramites=tramites, q=q)


@app.route("/registrar", methods=["GET", "POST"])
@login_required
def registrar():
    if request.method == "POST":
        dni = request.form.get("dni", "").strip()
        nombres = request.form.get("nombres", "").strip()
        telefono = request.form.get("telefono", "").strip()
        correo = request.form.get("correo", "").strip()
        direccion = request.form.get("direccion", "").strip()

        datos_tramite = {
            "tipo_tramite": request.form.get("tipo_tramite"),
            "area": request.form.get("area"),
            "documentos_completos": request.form.get("documentos_completos"),
            "num_derivaciones": request.form.get("num_derivaciones", 1),
            "dias_transcurridos": request.form.get("dias_transcurridos", 1),
            "carga_area": request.form.get("carga_area"),
        }

        if not dni or not nombres:
            flash("Debe ingresar DNI y nombres del ciudadano.", "error")
            return redirect(url_for("registrar"))

        riesgo, probabilidad = predecir_riesgo(datos_tramite)
        prioridad = prioridad_desde_riesgo(riesgo)
        codigo = crear_codigo_expediente()
        fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with conectar_db() as conn:
            ciudadano = conn.execute("SELECT id FROM ciudadanos WHERE dni = ?", (dni,)).fetchone()
            if ciudadano:
                ciudadano_id = ciudadano["id"]
                conn.execute(
                    """
                    UPDATE ciudadanos
                    SET nombres = ?, telefono = ?, correo = ?, direccion = ?
                    WHERE id = ?
                    """,
                    (nombres, telefono, correo, direccion, ciudadano_id),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO ciudadanos (dni, nombres, telefono, correo, direccion)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (dni, nombres, telefono, correo, direccion),
                )
                ciudadano_id = cursor.lastrowid

            cursor = conn.execute(
                """
                INSERT INTO tramites (
                    codigo, ciudadano_id, tipo_tramite, area, documentos_completos,
                    num_derivaciones, dias_transcurridos, carga_area, riesgo_retraso,
                    probabilidad, prioridad, estado, observaciones, fecha_registro
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    codigo,
                    ciudadano_id,
                    datos_tramite["tipo_tramite"],
                    datos_tramite["area"],
                    datos_tramite["documentos_completos"],
                    int(datos_tramite["num_derivaciones"]),
                    int(datos_tramite["dias_transcurridos"]),
                    datos_tramite["carga_area"],
                    riesgo,
                    probabilidad,
                    prioridad,
                    "Registrado",
                    "Trámite registrado y evaluado automáticamente por el modelo ML.",
                    fecha,
                ),
            )
            tramite_id = cursor.lastrowid
            conn.execute(
                """
                INSERT INTO historial (tramite_id, estado_anterior, estado_nuevo, comentario, fecha)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tramite_id, None, "Registrado", "Registro inicial del trámite.", fecha),
            )
            conn.commit()

        flash(f"Trámite registrado. Riesgo: {riesgo}. Prioridad: {prioridad}.", "success")
        return redirect(url_for("detalle_tramite", tramite_id=tramite_id))

    return render_template(
        "registrar.html",
        tipos_tramite=TIPOS_TRAMITE,
        areas=AREAS,
        cargas=CARGAS,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            flash("Debe ingresar usuario y contraseña.", "error")
            return redirect(url_for("login"))

        with conectar_db() as conn:
            usuario = conn.execute(
                "SELECT * FROM usuarios WHERE username = ?",
                (username,),
            ).fetchone()

        if usuario is None or not check_password_hash(usuario["password_hash"], password):
            flash("Usuario o contraseña inválidos.", "error")
            return redirect(url_for("login"))

        session.clear()
        session["usuario_id"] = usuario["id"]
        session["username"] = usuario["username"]
        session["role"] = usuario["role"]

        flash(f"Bienvenido {usuario['username']}.", "success")
        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Sesión cerrada.", "success")
    return redirect(url_for("login"))


@app.route("/tramite/<int:tramite_id>")
@login_required
def detalle_tramite(tramite_id: int):
    with conectar_db() as conn:
        tramite = conn.execute(
            """
            SELECT t.*, c.dni, c.nombres, c.telefono, c.correo, c.direccion
            FROM tramites t
            JOIN ciudadanos c ON c.id = t.ciudadano_id
            WHERE t.id = ?
            """,
            (tramite_id,),
        ).fetchone()
        historial = conn.execute(
            "SELECT * FROM historial WHERE tramite_id = ? ORDER BY id DESC",
            (tramite_id,),
        ).fetchall()

    if not tramite:
        flash("Trámite no encontrado.", "error")
        return redirect(url_for("index"))

    return render_template("detalle.html", tramite=tramite, historial=historial, estados=ESTADOS)


@app.route("/tramite/<int:tramite_id>/estado", methods=["POST"])
@login_required
def cambiar_estado(tramite_id: int):
    nuevo_estado = request.form.get("estado")
    comentario = request.form.get("comentario", "").strip()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with conectar_db() as conn:
        tramite = conn.execute("SELECT estado FROM tramites WHERE id = ?", (tramite_id,)).fetchone()
        if not tramite:
            flash("Trámite no encontrado.", "error")
            return redirect(url_for("index"))

        estado_anterior = tramite["estado"]
        conn.execute(
            "UPDATE tramites SET estado = ?, observaciones = ? WHERE id = ?",
            (nuevo_estado, comentario, tramite_id),
        )
        conn.execute(
            """
            INSERT INTO historial (tramite_id, estado_anterior, estado_nuevo, comentario, fecha)
            VALUES (?, ?, ?, ?, ?)
            """,
            (tramite_id, estado_anterior, nuevo_estado, comentario, fecha),
        )
        conn.commit()

    flash("Estado actualizado. Se simuló la notificación al ciudadano.", "success")
    return redirect(url_for("detalle_tramite", tramite_id=tramite_id))


@app.route("/reportes")
@login_required
@role_required("administrador", "mesa de partes")
def reportes():
    with conectar_db() as conn:
        total = conn.execute("SELECT COUNT(*) AS total FROM tramites").fetchone()["total"]
        por_riesgo = conn.execute(
            "SELECT riesgo_retraso, COUNT(*) AS total FROM tramites GROUP BY riesgo_retraso"
        ).fetchall()
        por_estado = conn.execute(
            "SELECT estado, COUNT(*) AS total FROM tramites GROUP BY estado"
        ).fetchall()
        por_area = conn.execute(
            "SELECT area, COUNT(*) AS total FROM tramites GROUP BY area ORDER BY total DESC"
        ).fetchall()
        criticos = conn.execute(
            """
            SELECT t.*, c.nombres
            FROM tramites t
            JOIN ciudadanos c ON c.id = t.ciudadano_id
            WHERE riesgo_retraso = 'Alto'
            ORDER BY probabilidad DESC
            LIMIT 10
            """
        ).fetchall()

    riesgo_labels = [row["riesgo_retraso"] for row in por_riesgo]
    riesgo_values = [row["total"] for row in por_riesgo]
    estado_labels = [row["estado"] for row in por_estado]
    estado_values = [row["total"] for row in por_estado]
    area_labels = [row["area"] for row in por_area]
    area_values = [row["total"] for row in por_area]

    return render_template(
        "reportes.html",
        total=total,
        por_riesgo=por_riesgo,
        por_estado=por_estado,
        por_area=por_area,
        criticos=criticos,
        riesgo_labels=riesgo_labels,
        riesgo_values=riesgo_values,
        estado_labels=estado_labels,
        estado_values=estado_values,
        area_labels=area_labels,
        area_values=area_values,
    )


@app.route("/export-reportes")
@login_required
@role_required("administrador", "mesa de partes")
def export_reportes():
    with conectar_db() as conn:
        df_tramites = pd.read_sql_query(
            """
            SELECT t.codigo, c.dni, c.nombres, t.tipo_tramite, t.area,
                   t.documentos_completos, t.num_derivaciones, t.dias_transcurridos,
                   t.carga_area, t.riesgo_retraso, t.probabilidad, t.prioridad, t.estado,
                   t.fecha_registro
            FROM tramites t
            JOIN ciudadanos c ON c.id = t.ciudadano_id
            ORDER BY t.id DESC
            """,
            conn,
        )
        df_riesgo = pd.read_sql_query(
            "SELECT riesgo_retraso, COUNT(*) AS total FROM tramites GROUP BY riesgo_retraso",
            conn,
        )
        df_estado = pd.read_sql_query(
            "SELECT estado, COUNT(*) AS total FROM tramites GROUP BY estado",
            conn,
        )
        df_area = pd.read_sql_query(
            "SELECT area, COUNT(*) AS total FROM tramites GROUP BY area ORDER BY total DESC",
            conn,
        )

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_tramites.to_excel(writer, sheet_name="Tramites", index=False)
        df_riesgo.to_excel(writer, sheet_name="Riesgo", index=False)
        df_estado.to_excel(writer, sheet_name="Estados", index=False)
        df_area.to_excel(writer, sheet_name="Areas", index=False)
    output.seek(0)

    return send_file(
        output,
        download_name="reportes_tramites.xlsx",
        as_attachment=True,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    inicializar_db()
    asegurar_modelo()
    app.run(debug=True)
