Flask como centro de comunicación del robot
Arquitectura general

El funcionamiento del robot se puede dividir en diferentes etapas. La cámara captura imágenes, estas pasan por un proceso de análisis y posteriormente los diferentes módulos utilizan la información obtenida.

La arquitectura general sería la siguiente:

text
             CÁMARA
                │
                ▼
          CAPTURA DE FRAME
                │
                ▼
          PROCESAMIENTO
                │
       ┌────────┼─────────┐
       │        │         │
       ▼        ▼         ▼
    VISTA    DETECCIÓN  NAVEGACIÓN
    WEB                  │
                         ▼
                      CONTROL
                         │
                         ▼
                       MOTORES


Cada módulo tiene una responsabilidad específica:

OpenCV: procesa las imágenes y realiza operaciones de visión artificial.
Picamera2: captura los frames de la cámara.
Detección: identifica objetos, obstáculos u otros elementos del entorno.
Navegación: interpreta la información y calcula las acciones que debe realizar el robot.
Motores: ejecutan físicamente los movimientos.
Flask: publica información del robot y recibe órdenes externas.

Importante: Flask no debe encargarse del procesamiento de imágenes ni de calcular la navegación. Su función principal es servir como centro de comunicación entre el robot y otros dispositivos.

1. Primer concepto: Rutas (Routes)

Una ruta es una dirección que permite acceder a una funcionalidad específica del programa mediante una petición HTTP.

Por ejemplo:

python
@app.route("/")


Equivale a acceder a:

text
http://192.168.50.2:5000/


Otro ejemplo:

python
@app.route("/estado")


Equivale a:

text
http://192.168.50.2:5000/estado


Cada ruta puede ejecutar una función diferente dependiendo de la petición recibida.

Ejemplo: consultar el estado del robot
python
@app.route("/estado")
def estado():

    return {
        "bateria": 95,
        "velocidad": 0.3,
        "camara": True
    }


Al acceder a:

text
http://192.168.50.2:5000/estado


Flask devuelve una respuesta en formato JSON:

json
{
    "bateria": 95,
    "velocidad": 0.3,
    "camara": true
}


Esto permite que una computadora, un celular o una interfaz web consulte información del robot sin necesidad de acceder directamente a sus módulos internos.

2. Segundo concepto: HTML y vista web

Flask también puede entregar contenido HTML para construir una interfaz web.

En una primera instancia, la página puede ser muy sencilla, pero posteriormente podemos desarrollar una interfaz más elaborada que permita visualizar diferentes elementos del robot.

Por ejemplo:

python
@app.route("/")
def inicio():

    return """
    <html>

        <head>
            <title>Robot Tesis</title>
        </head>

        <body>

            <h1>Robot Tesis</h1>

            <img src="/video_feed">

        </body>

    </html>
    """


Con esta estructura tendríamos una página web que intenta mostrar el vídeo proporcionado por la ruta /video_feed.

Para que funcione, también necesitamos implementar un endpoint que genere y entregue los frames de vídeo.

Por ejemplo, mediante una respuesta HTTP de tipo multipart/x-mixed-replace, podemos transmitir imágenes consecutivas y generar un vídeo en el navegador.

De esta manera, la interfaz web puede mostrar lo que está observando la cámara del robot en tiempo real.

3. Tercer concepto: Endpoints para control

Además de mostrar información, Flask puede recibir instrucciones para controlar el robot.

Imaginemos que queremos que el robot avance cuando accedemos a una ruta específica.

python
@app.route("/forward")
def forward():

    motor.avanzar()

    return "OK"


Al acceder a:

text
http://192.168.50.2:5000/forward


Se ejecutaría la función motor.avanzar().

De esta manera, una petición HTTP puede convertirse en una orden para el hardware del robot.

Sin embargo, para controlar un robot es recomendable utilizar métodos HTTP adecuados, como POST, en lugar de ejecutar movimientos mediante peticiones GET.

Ejemplo: controlar los motores
python
@app.route("/forward", methods=["POST"])
def forward():

    motor.avanzar()

    return {"status": "OK"}


@app.route("/stop", methods=["POST"])
def stop():

    motor.detener()

    return {"status": "OK"}


En este caso:

/forward: solicita que el robot avance.
/stop: solicita que el robot se detenga.

Nota: estos ejemplos representan la comunicación entre Flask y el módulo de motores. La implementación real debe incluir las medidas de seguridad necesarias, como detener los motores ante una pérdida de comunicación.

4. Cuarto concepto: Captura de imágenes

Actualmente podemos estar utilizando OpenCV para guardar imágenes directamente mediante:

python
cv2.imwrite("foto.jpg", frame)


Esto permite guardar una imagen en el almacenamiento del dispositivo.

Sin embargo, si queremos integrar esta funcionalidad con Flask, podemos crear un endpoint que permita solicitar una captura desde otro dispositivo.

Por ejemplo:

python
@app.route("/capture", methods=["POST"])
def capture():

    frame = camera.capture()

    cv2.imwrite("foto.jpg", frame)

    return {"status": "Guardada"}


En este ejemplo, al recibir una petición POST en /capture, Flask solicita una captura a la cámara y guarda el resultado.

La respuesta sería:

json
{
    "status": "Guardada"
}


La idea es que la captura pueda solicitarse desde una interfaz web o desde cualquier dispositivo conectado a la red.

Importante: camera.capture() es un ejemplo conceptual. La implementación real debe utilizar el método de captura correspondiente a la biblioteca que estemos utilizando, por ejemplo, Picamera2.

También es recomendable evitar que Flask y otros módulos intenten acceder simultáneamente a la cámara sin un mecanismo de coordinación.

5. ¿Cómo debemos entender Flask dentro del proyecto?

Un error común es pensar que Flask solamente sirve para crear páginas web.

En realidad, dentro de nuestro proyecto podemos utilizarlo como una interfaz de comunicación entre el robot y el exterior.

La diferencia de enfoque sería:

❌ No pensar:

text
Flask = Página web


✅ Pensar:

text
Flask = Centro de comunicación del robot


Esto significa que Flask puede cumplir dos funciones principales:

Publicar información: mostrar el estado del robot, transmitir imágenes y proporcionar información de los diferentes módulos.
Recibir instrucciones: aceptar órdenes externas para solicitar movimientos, capturas o cambios de estado.
Distribución de responsabilidades
Componente	Responsabilidad
Picamera2	Captura de vídeo e imágenes
OpenCV	Procesamiento de imágenes
Detección	Identificación de objetos y obstáculos
Navegación	Cálculo de decisiones y movimientos
Motores	Ejecución física de movimientos
Flask	Comunicación, publicación de información y recepción de órdenes
HTML/CSS/JavaScript	Construcción de la interfaz web
6. Arquitectura que buscamos implementar

La idea final es que cada módulo funcione de manera independiente, pero que todos puedan comunicarse entre sí.

text
                  ROBOT
                    │
          ┌─────────┴─────────┐
          │                   │
          ▼                   ▼
       CÁMARA              MOTORES
          │                   ▲
          ▼                   │
      PICAMERA2               │
          │                   │
          ▼                   │
        OPENCV                │
          │                   │
          ▼                   │
      DETECCIÓN               │
          │                   │
          ▼                   │
      NAVEGACIÓN ─────────────┘
          │
          ▼
        FLASK
          │
          ▼
     INTERFAZ WEB
          │
          ▼
       USUARIO


Este esquema representa una visión simplificada de la comunicación. Flask también podrá consultar información de los módulos y recibir órdenes desde la interfaz web.

Objetivo: mantener separado el procesamiento del robot y la comunicación web. De esta manera, podremos modificar la interfaz, la navegación o el sistema de visión artificial sin tener que reconstruir todo el proyecto.