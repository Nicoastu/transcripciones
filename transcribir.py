import os
from concurrent.futures import ProcessPoolExecutor
from faster_whisper import WhisperModel
from tqdm import tqdm
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# --- Función del Trabajador (Worker) ---
def procesar_video_individual(args):
    # Desempaquetamos los 4 argumentos: video, salida, TAMAÑO DEL MODELO, hilos
    ruta_video, carpeta_salida, modelo_size, num_hilos = args
    
    # Parches para que funcione bien con multiprocessing y librerías de HuggingFace
    os.environ["PATH"] += os.pathsep + os.getcwd()
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    nombre_archivo = os.path.basename(ruta_video)
    nombre_sin_ext = os.path.splitext(nombre_archivo)[0]
    ruta_final = os.path.join(carpeta_salida, f"{nombre_sin_ext}.txt")

    # Si ya existe el txt, nos lo saltamos
    if os.path.exists(ruta_final):
        return f"⏩ Saltado: {nombre_archivo}"

    try:
        # Inicializamos el modelo con el tamaño recibido (modelo_size)
        model = WhisperModel(
            modelo_size,        # <--- Aquí usa el modelo dinámico (small, medium, large-v3, etc.)
            device="cpu", 
            compute_type="int8", 
            cpu_threads=num_hilos 
        )

        segments, _ = model.transcribe(ruta_video, beam_size=1) 

        texto_completo = []
        for segment in segments:
            texto_completo.append(segment.text)

        with open(ruta_final, "w", encoding="utf-8") as f:
            f.write(" ".join(texto_completo))
            
        return f"✅ Completado: {nombre_archivo} (Modelo: {modelo_size})"

    except Exception as e:
        return f"❌ Error en {nombre_archivo}: {e}"

# --- Función Principal ---
def main():
    carpeta_videos = "./videos"
    carpeta_salida = "./transcripciones"
    
    if not os.path.exists(carpeta_salida):
        os.makedirs(carpeta_salida)

    # 1. Lectura de Configuración del .env
    modo = os.getenv("MODO", "UNO").upper()
    max_workers = int(os.getenv("WORKERS", 2))
    num_hilos = int(os.getenv("HILOS_POR_VIDEO", 4))
    
    # NUEVO: Leemos el tamaño del modelo (por defecto "small" si no se define)
    modelo_seleccionado = os.getenv("MODEL_SIZE", "small")

    # Buscamos videos
    todos_los_archivos = [f for f in os.listdir(carpeta_videos) if f.endswith(".mp4")]
    
    if not todos_los_archivos:
        print("⚠️ No se encontraron videos en la carpeta './videos'.")
        return

    videos_a_procesar = []
    
    # 2. Preparación de la cola de trabajo
    if modo == "TODOS":
        print(f"🚀 MODO TURBO ACTIVO")
        print(f"📂 Videos encontrados: {len(todos_los_archivos)}")
        print(f"🧠 Modelo IA: {modelo_seleccionado}")  # Confirmación visual
        print(f"⚙️  Configuración: {max_workers} videos simultáneos | {num_hilos} hilos por video.")
        print("-" * 50)
        
        for archivo in todos_los_archivos:
            ruta_completa = os.path.join(carpeta_videos, archivo)
            # Pasamos 'modelo_seleccionado' a la tupla de argumentos
            videos_a_procesar.append((ruta_completa, carpeta_salida, modelo_seleccionado, num_hilos))
            
    else: 
        print("--- Selección Manual ---")
        for a in todos_los_archivos:
            print(f" -> {a}")
        nombre = input("\nEscribe el nombre del video (con .mp4): ")
        ruta_completa = os.path.join(carpeta_videos, nombre)
        
        if not os.path.exists(ruta_completa):
            print("❌ El archivo no existe.")
            return

        print(f"🧠 Usando modelo: {modelo_seleccionado}")
        # En modo UNO forzamos 1 worker, pero pasamos el modelo configurado
        videos_a_procesar.append((ruta_completa, carpeta_salida, modelo_seleccionado, num_hilos))
        
        max_workers = 1 

    print("\nIniciando transcripción... (Puede tardar dependiendo del modelo)")
    
    # 3. Ejecución Paralela
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        resultados = list(tqdm(executor.map(procesar_video_individual, videos_a_procesar), 
                               total=len(videos_a_procesar), 
                               unit="video"))

    print("\n--- Resumen Final ---")
    for res in resultados:
        print(res)

if __name__ == "__main__":
    main()