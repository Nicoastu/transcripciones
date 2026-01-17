import os
from concurrent.futures import ProcessPoolExecutor
from faster_whisper import WhisperModel
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# Función que ejecuta cada trabajador
def procesar_video_individual(args):
    # Desempaquetamos los 4 argumentos ahora (agregamos num_hilos)
    ruta_video, carpeta_salida, modelo_size, num_hilos = args
    
    os.environ["PATH"] += os.pathsep + os.getcwd()
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    nombre_archivo = os.path.basename(ruta_video)
    nombre_sin_ext = os.path.splitext(nombre_archivo)[0]
    ruta_final = os.path.join(carpeta_salida, f"{nombre_sin_ext}.txt")

    if os.path.exists(ruta_final):
        return f"⏩ Saltado: {nombre_archivo}"

    try:
        # AQUI ESTÁ EL CAMBIO: Le decimos a la IA cuántos hilos usar
        model = WhisperModel(
            modelo_size, 
            device="cpu", 
            compute_type="int8", 
            cpu_threads=num_hilos  # <--- Control de potencia
        )

        segments, _ = model.transcribe(ruta_video, beam_size=1) 

        texto_completo = []
        for segment in segments:
            texto_completo.append(segment.text)

        with open(ruta_final, "w", encoding="utf-8") as f:
            f.write(" ".join(texto_completo))
            
        return f"✅ Completado: {nombre_archivo}"

    except Exception as e:
        return f"❌ Error en {nombre_archivo}: {e}"

def main():
    carpeta_videos = "./videos"
    carpeta_salida = "./transcripciones"
    
    if not os.path.exists(carpeta_salida):
        os.makedirs(carpeta_salida)

    modo = os.getenv("MODO", "UNO").upper()
    
    # Leemos la configuración del .env
    max_workers = int(os.getenv("WORKERS", 2))
    num_hilos = int(os.getenv("HILOS_POR_VIDEO", 4)) # Por defecto 4 si no está en .env
    
    todos_los_archivos = [f for f in os.listdir(carpeta_videos) if f.endswith(".mp4")]
    
    if not todos_los_archivos:
        print("No hay videos.")
        return

    videos_a_procesar = []
    
    if modo == "TODOS":
        print(f"🚀 MODO TURBO: {len(todos_los_archivos)} videos en cola.")
        print(f"⚙️ Configuración: {max_workers} videos a la vez | {num_hilos} hilos por video.")
        
        for archivo in todos_los_archivos:
            ruta_completa = os.path.join(carpeta_videos, archivo)
            # Pasamos num_hilos a la lista de argumentos
            videos_a_procesar.append((ruta_completa, carpeta_salida, "small", num_hilos))
            
    else: 
        print("--- Videos disponibles ---")
        for a in todos_los_archivos:
            print(f" -> {a}")
        nombre = input("\nNombre del video (con .mp4): ")
        ruta_completa = os.path.join(carpeta_videos, nombre)
        
        # En modo UNO, forzamos 1 worker, pero usamos los hilos que configuraste
        videos_a_procesar.append((ruta_completa, carpeta_salida, "small", num_hilos))
        max_workers = 1 

    print("\nIniciando motores... (Esto consumirá CPU al 100%)")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        resultados = list(tqdm(executor.map(procesar_video_individual, videos_a_procesar), 
                               total=len(videos_a_procesar), 
                               unit="video"))

    print("\n--- Resumen ---")
    for res in resultados:
        print(res)

if __name__ == "__main__":
    main()