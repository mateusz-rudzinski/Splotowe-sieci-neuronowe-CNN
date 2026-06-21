---
title: "Splotowe sieci neuronowe (CNN)"
tags: [data-science, deep-learning, cnn, computer-vision, sieci-neuronowe]
created: 2026-06-21
status: complete
autor: "Mateusz Rudziński"
---

# Splotowe sieci neuronowe (CNN)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1d4xI_AfAhnScC0zhPapq_i8UV5cw_AXC?usp=sharing)

Splotowe sieci neuronowe (*Convolutional Neural Networks*, CNN) to klasa głębokich sieci neuronowych zaprojektowana specjalnie do przetwarzania danych o strukturze siatki — w szczególności obrazów. Stanowią fundament nowoczesnego widzenia komputerowego i są bezpośrednią podstawą architektur takich jak YOLO, ResNet czy EfficientNet.

---

## Cel i zakres zastosowania

CNN rozwiązują fundamentalny problem klasycznych sieci w pełni połączonych (*fully connected*) przy pracy z obrazami: eksplozję liczby parametrów. Obraz 1024×1024 px w RGB to ponad 3 miliony wartości wejściowych — sieć w pełni połączona musiałaby utrzymywać miliardowe macierze wag, co jest obliczeniowo niewykonalne i podatne na przeuczenie.

CNN wprowadzają trzy kluczowe założenia indukcyjne (*inductive biases*), które redukują ten problem:

| Założenie | Opis | Konsekwencja |
|-----------|------|-------------|
| **Lokalność** | Cechy wizualne (krawędź, tekstura) zależą od lokalnego sąsiedztwa pikseli | Małe filtry zamiast pełnych połączeń |
| **Ekwiwariancja translacyjna** | Ten sam wzorzec może pojawić się w dowolnym miejscu obrazu | Współdzielenie wag filtra po całym obrazie |
| **Hierarchia cech** | Proste cechy (krawędzie) składają się na złożone (kształty, obiekty) | Głęboka architektura warstwowa |

**Typowe zastosowania CNN:**
- Klasyfikacja obrazów (ImageNet, diagnostyka medyczna)
- Detekcja obiektów (YOLO, Faster R-CNN, SSD)
- Segmentacja semantyczna (U-Net, DeepLab)
- Rozpoznawanie twarzy i gestów
- Analiza preparatów histopatologicznych (diagnostyka wspomagana komputerowo, CAD)

---

## Architektura CNN

Typowa CNN składa się z naprzemiennych warstw przetwarzania, zakończonych klasyfikatorem.

```mermaid
flowchart LR
    A["Obraz wejściowy\nH × W × C"]
    B["Warstwa splotowa\nConv2D + ReLU"]
    C["Warstwa poolingu\nMax Pooling"]
    D["Kolejne bloki\nConv + Pool"]
    E["Spłaszczenie\nFlatten"]
    F["Klasyfikator\nFC + Softmax"]

    A --> B --> C --> D --> E --> F

    classDef phase  fill:#e8f0fe,stroke:#1967d2,color:#174ea6
    classDef eval   fill:#fef3e2,stroke:#ea8600,color:#b5560a
    classDef deploy fill:#e6f4ea,stroke:#137333,color:#0d652d

    class A,B,C,D phase
    class E eval
    class F deploy
```

---

## Warstwa splotowa — rdzeń CNN

### Operacja splotu dyskretnego

Warstwa splotowa stosuje zestaw **filtrów** (zwanych też jądrami, *kernels*) do obrazu wejściowego. Każdy filtr o rozmiarze $k \times k$ przesuwa się po obrazie i oblicza iloczyn skalarny z lokalnym fragmentem wejścia.

Dla obrazu wejściowego $I$ o rozmiarach $H \times W$ oraz filtra $K$ o rozmiarze $k \times k$, wartość mapy cech (*feature map*) $S$ w pozycji $(i, j)$ wynosi:

$$S(i, j) = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} I(i+m,\; j+n) \cdot K(m, n) + b$$

gdzie $b$ to wyraz wolny (*bias*).

Rozmiar wyjściowej mapy cech zależy od parametrów:
- **Krok** (*stride*) $s$ — o ile pikseli przesuwa się filtr
- **Dopełnienie** (*padding*) $p$ — ile pikseli zer dodajemy wokół obrazu

$$H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1$$

> [!NOTE] Współdzielenie wag
> Ten sam filtr $K$ jest stosowany do każdej pozycji obrazu. Sieć uczy się **jednego** zestawu wag filtra zamiast osobnych wag dla każdej pozycji — to jest źródłem ekwiwariancji translacyjnej i radykalnej redukcji liczby parametrów.

### Implementacja splotu w NumPy

Poniżej implementacja splotu 2D od podstaw, bez użycia bibliotek głębokiego uczenia:

```python
import numpy as np

def conv2d(image: np.ndarray, kernel: np.ndarray,
           stride: int = 1, padding: int = 0) -> np.ndarray:
    """
    Splot 2D dla obrazu jednokanałowego.

    Args:
        image:   tablica (H, W) — obraz wejściowy
        kernel:  tablica (k, k) — filtr/jądro splotu
        stride:  krok przesuwania filtra
        padding: liczba zer dodawanych wokół obrazu

    Returns:
        feature_map: tablica (H_out, W_out) — mapa cech
    """
    H, W = image.shape
    k = kernel.shape[0]

    # Dopełnienie zerami
    if padding > 0:
        image = np.pad(image, pad_width=padding, mode='constant', constant_values=0)
        H, W = image.shape

    H_out = (H - k) // stride + 1
    W_out = (W - k) // stride + 1
    feature_map = np.zeros((H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            # Wycinek obrazu odpowiadający pozycji filtra
            patch = image[i*stride : i*stride+k,
                          j*stride : j*stride+k]
            # Iloczyn skalarny + akumulacja
            feature_map[i, j] = np.sum(patch * kernel)

    return feature_map


# ── Przykład: wykrywanie krawędzi pionowych ──────────────────────────────────
# Filtr Sobela (detekcja krawędzi pionowych)
sobel_x = np.array([
    [-1,  0,  1],
    [-2,  0,  2],
    [-1,  0,  1]
], dtype=float)

# Prosty obraz testowy 6×6
image = np.array([
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1, 1],
], dtype=float)

result = conv2d(image, sobel_x, stride=1, padding=0)
print("Mapa cech (krawędzie pionowe):")
print(result)
# Oczekiwane: wysokie wartości w kolumnie 2 (granica 0→1)
```

### Wizualizacja działania filtra

```python
import numpy as np
import matplotlib.pyplot as plt

def visualize_conv(image, kernel, title="Splot"):
    feature_map = conv2d(image, kernel)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title(f'Obraz wejściowy {image.shape}')
    axes[0].axis('off')

    axes[1].imshow(kernel, cmap='RdBu', vmin=-2, vmax=2)
    axes[1].set_title(f'Filtr {kernel.shape}')
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            axes[1].text(j, i, f'{kernel[i,j]:.0f}',
                         ha='center', va='center', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(feature_map, cmap='hot')
    axes[2].set_title(f'Mapa cech {feature_map.shape}')
    axes[2].axis('off')

    plt.colorbar(axes[2].images[0], ax=axes[2], fraction=0.046)
    plt.tight_layout()
    plt.show()
    return feature_map

visualize_conv(image, sobel_x, title="Filtr Sobela — detekcja krawędzi pionowych")
```

---

## Funkcje aktywacji

Po operacji splotu stosuje się nieliniową funkcję aktywacji. Bez niej stos warstw liniowych redukuje się do jednej transformacji liniowej — sieć traci zdolność modelowania złożonych wzorców.

**ReLU** (*Rectified Linear Unit*) — dominujący wybór w CNN:

$$\text{ReLU}(x) = \max(0, x)$$

Zalety ReLU: prostota obliczeniowa, brak problemu zanikającego gradientu dla $x > 0$, rzadka aktywacja sieci (*sparse activation*).

```python
def relu(x: np.ndarray) -> np.ndarray:
    """Funkcja aktywacji ReLU — element-wise."""
    return np.maximum(0, x)

# Przykład — po splocie stosujemy ReLU
feature_map_raw = conv2d(image, sobel_x)
feature_map_relu = relu(feature_map_raw)

print("Przed ReLU (min, max):", feature_map_raw.min(), feature_map_raw.max())
print("Po ReLU  (min, max):", feature_map_relu.min(), feature_map_relu.max())
# Po ReLU: wartości ujemne (krawędzie w drugą stronę) są zerowane
```

---

## Warstwa poolingu

Warstwa poolingu redukuje rozmiar przestrzenny mapy cech, zachowując najistotniejsze informacje. Pełni dwie role: zmniejsza liczbę parametrów w kolejnych warstwach oraz wprowadza niezmienność na małe przesunięcia.

**Max Pooling** — najczęściej stosowany:

$$P(i, j) = \max_{0 \le m < k,\; 0 \le n < k} S(i \cdot s + m,\; j \cdot s + n)$$

```python
def max_pool2d(feature_map: np.ndarray,
               pool_size: int = 2, stride: int = 2) -> np.ndarray:
    """
    Max Pooling 2D.

    Args:
        feature_map: tablica (H, W)
        pool_size:   rozmiar okna poolingu
        stride:      krok przesuwania okna

    Returns:
        pooled: tablica (H_out, W_out) — po poolingu
    """
    H, W = feature_map.shape
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1
    pooled = np.zeros((H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            patch = feature_map[i*stride : i*stride+pool_size,
                                j*stride : j*stride+pool_size]
            pooled[i, j] = np.max(patch)  # Max Pooling

    return pooled

# Przykład
after_pool = max_pool2d(feature_map_relu, pool_size=2, stride=2)
print(f"Przed poolingiem: {feature_map_relu.shape}")
print(f"Po poolingu 2×2:  {after_pool.shape}")
# Rozmiar zmniejsza się 2-krotnie w każdym wymiarze
```

---

## Uczenie CNN — propagacja wsteczna

CNN uczy się metodą **gradientowego zejścia** (*gradient descent*). Dla każdego przykładu treningowego obliczamy błąd predykcji (funkcja straty), a następnie propagujemy gradient tego błędu wstecz przez sieć, aktualizując wagi filtrów.

### Funkcja straty

Dla klasyfikacji wieloklasowej najczęściej stosuje się **entropię krzyżową** (*cross-entropy loss*):

$$\mathcal{L} = -\sum_{c=1}^{C} y_c \log(\hat{y}_c)$$

gdzie $y_c \in \{0, 1\}$ to etykieta prawdziwa (one-hot), $\hat{y}_c$ to predykowane prawdopodobieństwo klasy $c$, $C$ to liczba klas.

### Aktualizacja wag

Wagi filtra $K$ aktualizowane są regułą gradientowego zejścia:

$$K \leftarrow K - \eta \cdot \frac{\partial \mathcal{L}}{\partial K}$$

gdzie $\eta$ to współczynnik uczenia (*learning rate*). Gradient $\frac{\partial \mathcal{L}}{\partial K}$ obliczany jest przez regułę łańcuchową (*chain rule*) wstecz przez wszystkie warstwy sieci.

> [!IMPORTANT] Reguła łańcuchowa jako fundament
> Gradient straty względem wag filtra w warstwie $l$ zależy od gradientów wszystkich warstw **głębszych** ($l+1, l+2, \ldots$). Dlatego obliczenia propagujemy od wyjścia sieci w kierunku wejścia — stąd nazwa *propagacja wsteczna* (backpropagation).

### Gradient przez splot (intuicja)

Gradient straty względem filtra $K$ to splot obrazu wejściowego z gradientem mapy cech:

$$\frac{\partial \mathcal{L}}{\partial K(m,n)} = \sum_{i,j} \frac{\partial \mathcal{L}}{\partial S(i,j)} \cdot I(i+m, j+n)$$

Gradient względem obrazu wejściowego (potrzebny do propagacji dalej w głąb sieci) to splot **transponowany** gradientu mapy cech z obróconym filtrem:

$$\frac{\partial \mathcal{L}}{\partial I(i,j)} = \sum_{m,n} \frac{\partial \mathcal{L}}{\partial S(i-m, j-n)} \cdot K(m, n)$$

```python
def conv2d_backward(d_output: np.ndarray, image: np.ndarray,
                    kernel: np.ndarray) -> tuple:
    """
    Propagacja wsteczna przez warstwę splotową.

    Args:
        d_output: gradient straty względem wyjścia splotu (H_out, W_out)
        image:    obraz wejściowy (H, W)
        kernel:   filtr (k, k)

    Returns:
        d_kernel: gradient względem wag filtra (k, k)
        d_image:  gradient względem obrazu wejściowego (H, W)
    """
    k = kernel.shape[0]
    H_out, W_out = d_output.shape
    d_kernel = np.zeros_like(kernel)
    d_image  = np.zeros_like(image)

    for i in range(H_out):
        for j in range(W_out):
            # Gradient względem filtra: patch_ij * d_output[i,j]
            d_kernel += image[i:i+k, j:j+k] * d_output[i, j]
            # Gradient względem wejścia: filtr * d_output[i,j]
            d_image[i:i+k, j:j+k] += kernel * d_output[i, j]

    return d_kernel, d_image
```

---

## Pełny przebieg: forward + backward

```python
import numpy as np

# ── Inicjalizacja ─────────────────────────────────────────────────────────────
np.random.seed(42)
image  = np.random.randn(8, 8)          # obraz 8×8
kernel = np.random.randn(3, 3) * 0.1   # filtr 3×3, małe wagi
lr     = 0.01                            # learning rate

# ── Forward pass ──────────────────────────────────────────────────────────────
feature_map = conv2d(image, kernel)          # splot
feature_map_act = relu(feature_map)          # aktywacja ReLU

# ── Symulacja gradientu z warstwy wyżej (np. z funkcji straty) ───────────────
# W prawdziwej sieci ten gradient przychodzi z kolejnych warstw
d_output = np.random.randn(*feature_map_act.shape)

# Gradient przez ReLU (pochodna ReLU: 1 gdy x>0, 0 gdy x<=0)
d_relu = d_output * (feature_map > 0).astype(float)

# ── Backward pass ─────────────────────────────────────────────────────────────
d_kernel, d_image = conv2d_backward(d_relu, image, kernel)

# ── Aktualizacja wag filtra ───────────────────────────────────────────────────
kernel_updated = kernel - lr * d_kernel

print(f"Norma gradientu filtra: {np.linalg.norm(d_kernel):.4f}")
print(f"Zmiana wag filtra:      {np.linalg.norm(kernel_updated - kernel):.6f}")
```

---

## Hierarchia cech w CNN

Kluczową właściwością CNN jest **automatyczne uczenie się hierarchii cech** — od prostych do złożonych, wraz z głębokością sieci.

```mermaid
flowchart TD
    A["Warstwa 1\nKrawędzie · Gradienty intensywności"]
    B["Warstwa 2\nTekstury · Kombinacje krawędzi"]
    C["Warstwa 3\nCzęści obiektów · Lokalne wzorce"]
    D["Warstwa 4+\nObiekty · Semantyczne reprezentacje"]
    E["Klasyfikator\nDecyzja końcowa"]

    A -->|"filtry 3×3\nkrawędzie H/V/diagonal"| B
    B -->|"filtry 3×3\ntekstury, rogi"| C
    C -->|"filtry 3×3\nczęści twarzy, koła, krawędzie narządów"| D
    D --> E

    classDef phase  fill:#e8f0fe,stroke:#1967d2,color:#174ea6
    classDef eval   fill:#fef3e2,stroke:#ea8600,color:#b5560a
    classDef deploy fill:#e6f4ea,stroke:#137333,color:#0d652d

    class A,B,C,D phase
    class E deploy
```

> [!EXAMPLE] CNN w histopatologii — detekcja kłębuszków nerkowych
> W zadaniu automatycznej detekcji kłębuszków nerkowych na obrazach histopatologicznych model CNN uczy się hierarchicznie:
> - **Warstwy 1–2:** krawędzie komórek, gradienty barwienia H&E
> - **Warstwy 3–4:** tekstury tkanki nerkowej, granice struktur anatomicznych
> - **Warstwy 5+:** kształt i lokalizacja całego kłębuszka
>
> Jest to typowy przykład zastosowania CNN w diagnostyce wspomaganej komputerowo (CAD) — model zastępuje żmudną ręczną analizę preparatów przez patologa.

---

## Od CNN do YOLO

YOLO (*You Only Look Once*) to architektura detekcji obiektów zbudowana na fundamencie CNN. Zamiast klasyfikować obraz globalnie, YOLO dzieli go na siatkę $S \times S$ komórek i dla każdej komórki przewiduje jednocześnie:
- lokalizację bounding boxów (współrzędne $x, y, w, h$)
- pewność detekcji (*objectness score*)
- prawdopodobieństwa klas

### Funkcja straty YOLO

Łączna strata YOLO to suma czterech składowych:

$$\mathcal{L}_{YOLO} = \lambda_{coord} \cdot \mathcal{L}_{bbox} + \mathcal{L}_{obj} + \lambda_{noobj} \cdot \mathcal{L}_{noobj} + \mathcal{L}_{cls}$$

gdzie:
- $\mathcal{L}_{bbox}$ — błąd lokalizacji bounding boxów (MSE współrzędnych)
- $\mathcal{L}_{obj}$ — błąd pewności detekcji w komórkach z obiektami
- $\mathcal{L}_{noobj}$ — kara za fałszywe alarmy w komórkach bez obiektów
- $\mathcal{L}_{cls}$ — błąd klasyfikacji (cross-entropy)
- $\lambda_{coord} = 5$, $\lambda_{noobj} = 0.5$ — wagi balansujące składowe

### IoU — miara jakości detekcji

*Intersection over Union* (IoU) mierzy dopasowanie przewidzianego bounding boxa do Ground Truth:

$$IoU = \frac{|B_{pred} \cap B_{gt}|}{|B_{pred} \cup B_{gt}|}$$

```python
def compute_iou(box_pred: np.ndarray, box_gt: np.ndarray) -> float:
    """
    Oblicza IoU między dwoma bounding boxami.

    Args:
        box_pred: [x1, y1, x2, y2] — przewidziany bbox
        box_gt:   [x1, y1, x2, y2] — Ground Truth bbox

    Returns:
        iou: wartość IoU w przedziale [0, 1]
    """
    # Część wspólna (intersection)
    x1 = max(box_pred[0], box_gt[0])
    y1 = max(box_pred[1], box_gt[1])
    x2 = min(box_pred[2], box_gt[2])
    y2 = min(box_pred[3], box_gt[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    # Sumy pól
    area_pred = (box_pred[2]-box_pred[0]) * (box_pred[3]-box_pred[1])
    area_gt   = (box_gt[2]-box_gt[0])   * (box_gt[3]-box_gt[1])
    union = area_pred + area_gt - intersection

    return intersection / union if union > 0 else 0.0

# Przykład
pred = np.array([100, 100, 200, 200])  # przewidziany bbox
gt   = np.array([110, 110, 210, 210])  # Ground Truth bbox
print(f"IoU = {compute_iou(pred, gt):.4f}")  # ~0.68
```

> [!NOTE] mAP50 a IoU
> Metryka mAP50 (mean Average Precision przy IoU=0.5) oznacza że detekcja jest uznana za poprawną (True Positive) jeśli IoU między predykcją a Ground Truth wynosi co najmniej 0.5. W praktycznych zastosowaniach CAD modele CNN osiągają mAP50 powyżej 0.90, co pozwala na skuteczne wsparcie diagnostyki klinicznej.

---

## Podsumowanie

| Komponent | Rola | Kluczowy wzór |
|-----------|------|---------------|
| Warstwa splotowa | Ekstrakcja cech lokalnych | $S(i,j) = \sum_{m,n} I(i{+}m, j{+}n) \cdot K(m,n) + b$ |
| ReLU | Nieliniowość | $\text{ReLU}(x) = \max(0, x)$ |
| Max Pooling | Redukcja przestrzenna | $P(i,j) = \max_{patch} S$ |
| Backpropagation | Uczenie wag | $K \leftarrow K - \eta \cdot \partial\mathcal{L}/\partial K$ |
| IoU | Ocena detekcji | $IoU = \frac{\text{intersection}}{\text{union}}$ |
| mAP50 | Metryka jakości modelu | Średnia AP dla IoU ≥ 0.5 |

CNN to nie tylko algorytm — to paradygmat uczenia reprezentacji, w którym sieć **sama odkrywa** jakie cechy są istotne dla zadania, bez ręcznej inżynierii cech. To właśnie dlatego zdominowały widzenie komputerowe i stanowią rdzeń nowoczesnych systemów diagnostyki wspomaganej komputerowo (CAD).


