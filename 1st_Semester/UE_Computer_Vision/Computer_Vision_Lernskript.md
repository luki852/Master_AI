# Computer Vision · Lernskript zur Vorlesung

Zwölf Kapitel folgen der Reihenfolge der PDFs in `VL_Slides`. Die Seitenangaben zählen ab der ersten PDF-Seite. Mit **Ergänzung** markierte Metriken und Herleitungen helfen beim Einordnen und Rechnen über den ausdrücklichen Folieninhalt hinaus.

| VL | Thema | Was du erklären oder berechnen können solltest |
|---:|---|---|
| 1 | Einführung | Bildentstehung und Inferenz unterscheiden |
| 2 | Digitale Bildaufnahme | Einen 3D-Punkt projizieren und eine Kamera kalibrieren |
| 3 | Bildverarbeitung | Faltung, Frequenzfilter und Bildpyramiden anwenden |
| 4 | Machine Learning | PCA, Eigenfaces und CNN-Klassifikation erklären |
| 5 | Merkmalsextraktion | SIFT-Schlüsselpunkte und Deskriptoren herleiten |
| 6 | Segmentierung | K-Means, Graph-Clustering, Hough und U-Net unterscheiden |
| 7 | Optical Flow | Flussgleichung, Lucas–Kanade und Horn–Schunck erklären |
| 8 | Objektdetektion | R-CNN und YOLO vergleichen sowie IoU, NMS und AP anwenden |
| 9 | Mehrbildgeometrie | Epipolarlinien, Disparität und 3D-Rekonstruktion verbinden |
| 10 | 3D Vision | Tiefenfehler, 3D-Repräsentationen und NeRF erklären |
| 11 | Trends | Generalisierung, multimodale Modelle und neue Sensorik einordnen |
| 12 | Q&A | Kursabschluss einordnen und die Verfahren gemeinsam wiederholen |

## 1 · Einführung und Überblick

**Kernaussagen**

- **Ein Digitalbild ist eine Messung einer Szene.** Beleuchtung, Oberflächen, Sichtpunkt, Optik und Sensor verändern das Bild. Unterschiedliche Szenen können dieselben Pixel ergeben.
- **Die Aufgabe bestimmt die Ausgabe.** Klassifikation liefert ein Bildlabel, Bewegungsschätzung Verschiebungen und Rekonstruktion Geometrie. Tracking verknüpft Objektbeobachtungen über mehrere Zeitpunkte.
- **Geometrische Modelle und Lernen ergänzen sich.** Die Folien spannen den Bogen von Mehrbildgeometrie und lokalen Features über Benchmarks bis zu AlexNet. Lichtfelder erweitern die Messung um die Richtung der Lichtstrahlen. Mehrere Aufnahmen lassen sich zu einer synthetischen Apertur kombinieren, etwa für eine nachträgliche Fokussierung.

**Von der Szene zur Aussage** (PDF-S. 29–39)

1. Eine beleuchtete Szene sendet oder reflektiert Licht zur Kamera.
2. Die Kamera bildet das Licht auf den Sensor ab. Das Ergebnis ist ein Raster mit Intensitäts- oder Farbwerten.
3. Das Verfahren nutzt die Pixel direkt oder berechnet Merkmale wie Kanten. Für Bewegung oder Rekonstruktion kommen oft weitere Bilder hinzu.
4. Ein Modell erzeugt aus den Beobachtungen die gesuchte Ausgabe. Zusatzannahmen wie konstante Beleuchtung oder bekannte Kamerageometrie machen die Inferenz bestimmter.

**Metriken · Ergänzung**

Ein Benchmark braucht eine klar definierte Aufgabe, passende Referenzdaten und eine Auswertungsregel. Für Klassifikation ist **Accuracy** der Anteil korrekt klassifizierter Bilder. Für Rekonstruktion misst der **Reprojektionsfehler** die Abweichung zwischen beobachteten und aus 3D vorhergesagten Bildpunkten. Ein kleiner Reprojektionsfehler belegt vor allem Konsistenz mit den verwendeten Ansichten.

*Folien · Forschungsbeispiele S. 7–28, Grundlagen und Aufgaben S. 29–40, Kursüberblick S. 43–44.* [VL 1](VL_Slides/Lec1_Introduction_and_Overview.pdf)

## 2 · Digitale Bildaufnahme

**Kernaussagen**

- **Optik bestimmt Lichtmenge, Schärfe und Verzerrung.** Eine größere Öffnung lässt mehr Licht ein. Bei vergleichbarer Aufnahmegeometrie führt sie zu geringerer Schärfentiefe. Reale Linsen können unter anderem radiale Verzeichnung und Vignettierung verursachen.
- **Perspektive skaliert mit der Tiefe.** In Kamerakoordinaten hängt die Abbildung von $X/Z$ und $Y/Z$ ab. Bei orthografischer Projektion entfällt diese Division. Parallele Raumgeraden können in der Perspektive zu einem gemeinsamen Fluchtpunkt laufen.
- **Intrinsik und Extrinsik beschreiben verschiedene Teile der Abbildung.** $K$ enthält unter anderem Pixelbrennweiten und Hauptpunkt. Rotation $R$ und Translation $t$ beschreiben den Wechsel von Welt- zu Kamerakoordinaten. Ein Bayer-Sensor tastet pro Position typischerweise eine Farbkomponente ab. Demosaicing schätzt die fehlenden Komponenten.

**Einen 3D-Punkt projizieren** (PDF-S. 20–31)

1. Transformiere den Weltpunkt $P_w$ gemäß $P_c=R(P_w-C)=RP_w+t$ in Kamerakoordinaten. $C$ ist das Kamerazentrum im Weltkoordinatensystem und $t=-RC$.
2. Dividiere die ersten beiden Kamerakoordinaten durch $Z_c$. Damit entsteht die normierte Bildposition $(X_c/Z_c,Y_c/Z_c)$ für einen sichtbaren Punkt vor der Kamera.
3. Falls das Modell Verzeichnung enthält, korrigiere die ideale Position zur erwarteten verzerrten Messposition. Bei radialer Verzeichnung hängt der Faktor vom Abstand zur optischen Achse ab.
4. Wandle mit $K$ in Pixelkoordinaten um. Ohne Skew und Verzeichnung gilt $u=f_xX_c/Z_c+c_x$ und $v=f_yY_c/Z_c+c_y$. Ohne Verzeichnung lassen sich die Schritte als $\tilde p\sim K[R\mid t]\tilde P_w$ zusammenfassen. Das Zeichen $\sim$ bedeutet Gleichheit bis auf einen homogenen Skalenfaktor.

**Schachbrettkalibrierung** (PDF-S. 32)

1. Fotografiere ein Muster mit bekannten Eckkoordinaten aus mehreren Positionen und Neigungen.
2. Bestimme seine 2D-Ecken pro Bild und ordne sie den bekannten Musterecken zu.
3. Schätze gemeinsame Intrinsik und Verzeichnung sowie eine Pose pro Aufnahme. Optimiere die Parameter so, dass die projizierten Ecken möglichst nahe an den beobachteten Ecken liegen.

**Metriken und Kenngrößen**

| Größe | Bedeutung |
|---|---|
| Reprojektionsfehler | Abstand $\lVert p_i-\hat p_i\rVert_2$ zwischen Messung und Projektion in Pixeln. Ein RMS-Wert fasst die Fehler über alle Punktbeobachtungen zusammen. |
| Signal-Rausch-Verhältnis (SNR) | Verhältnis von Signal- zu Rauschleistung. In dB gilt $10\log_{10}(P_{Signal}/P_{Rauschen})$. Höhere Werte bedeuten ein stärkeres Signal relativ zum Rauschen. |
| Blendenzahl | $N=f/D$ mit Brennweite $f$ und Öffnungsdurchmesser $D$. Bei gleicher Brennweite bedeutet f/16 eine kleinere Öffnung als f/4. |

*Folien · Optik und Sensor S. 4–17, Projektionsmodell und Kalibrierung S. 20–32.* [VL 2](VL_Slides/Lec2_Capturing_Digital_Images.pdf)

## 3 · Digitale Bildverarbeitung

**Kernaussagen**

- **Faltung ist eine lineare Filterung mit einem verschobenen Kernel.** Die Folien nennen die Operation *shift-invariant*. Für das resultierende Bild heißt das bei geeigneten Randannahmen: Verschiebt sich die Eingabe, verschiebt sich die Ausgabe mit. Diese Eigenschaft heißt auch Translationsäquivarianz.
- **Tiefpässe dämpfen schnelle Intensitätswechsel.** Der Boxfilter mittelt gleichmäßig, der Gaußfilter gewichtet nahe Pixel stärker. Ableitungen und Laplace-Filter heben Änderungen hervor. Schärfen kombiniert das Hochpasssignal mit dem Originalbild.
- **Faltung entspricht Multiplikation im Frequenzraum.** Die Umkehrung durch Division ist schlecht konditioniert, wenn die Filterantwort nahe null liegt. Regularisierung wie beim Wiener-Filter begrenzt die Rauschverstärkung.

**Sobel-Gradient per Faltung** (PDF-S. 6–24)

1. Lege fest, wie Bildränder behandelt werden, etwa mit Null-Padding oder Spiegelung. Null-Padding kann künstliche Kanten erzeugen.
2. Falte das Bild getrennt mit horizontalem und vertikalem Ableitungskernel. Dazu werden pro Position lokale Intensitäten mit den Kernelgewichten multipliziert und summiert. Bei mathematischer Faltung wird der Kernel in beiden Dimensionen gespiegelt. CNN-Bibliotheken führen dabei häufig Kreuzkorrelation ohne Spiegelung aus.
3. Berechne die Stärke $\sqrt{I_x^2+I_y^2}$ und die Richtung $\operatorname{atan2}(I_y,I_x)$. Die Gradientenrichtung steht senkrecht zur Kante. Das Vorzeichen hängt von der Kernelkonvention ab.

**Gauß- und Laplace-Pyramide** (PDF-S. 31–35)

1. Glätte die aktuelle Ebene mit einem Gaußfilter.
2. Taste sie gröber ab und wiederhole das für weitere Gaußebenen. Die vorherige Glättung reduziert Aliasing.
3. Erweitere für eine Laplace-Ebene die nächstgröbere Gaußebene wieder auf die aktuelle Größe. Subtrahiere die erweiterte Ebene von der aktuellen Gaußebene. Die Differenz speichert Details, die auf der gröberen Ebene fehlen.
4. Rekonstruiere vom gröbsten Restbild aus durch Hochskalieren und Addieren der gespeicherten Differenzen.

Für **Bildfusion im Gradientenraum** wählst oder kombinierst du erst die Zielgradienten $g$. Das bearbeitete Feld kann inkonsistent sein, sodass eine direkte Integration vom Weg abhängt. Eine Poisson-Rekonstruktion löst dann $\Delta I=\operatorname{div}g$ mit geeigneten Randwerten. Transponierte Faltung ist eine lernbare Methode zur räumlichen Vergrößerung von Feature Maps.

**Metriken und Kenngrößen**

- **Gradientenbetrag** misst lokale Kantenstärke. Kontrast und Rauschen beeinflussen den Wert.
- **Gauß-$\sigma$** gibt den Glättungsmaßstab vor. Ein größeres $\sigma$ unterdrückt feinere Strukturen über einen größeren Bereich.
- **MSE und PSNR · Ergänzung.** Bei verfügbarem Referenzbild sind $\mathrm{MSE}=\operatorname{mean}[(I-\hat I)^2]$ und $\mathrm{PSNR}=10\log_{10}(L^2/\mathrm{MSE})$ üblich. $L$ ist der maximale darstellbare Intensitätswert. Kleinere MSE und höhere PSNR bedeuten geringere Pixelabweichung bei gleicher Skalierung.

*Folien · Faltung und Fourier S. 6–28, Filter und Pyramiden S. 29–35, Dekonvolution und Fusion S. 36–46.* [VL 3](VL_Slides/Lec3_Digital_Image_Processing.pdf)

## 4 · Machine Learning

**Kernaussagen**

- **Lernverfahren unterscheiden sich durch das Trainingssignal.** Überwachtes Lernen verwendet Labels. Unüberwachtes Lernen sucht Strukturen in den Daten. Semi-supervised Learning verbindet gelabelte und ungelabelte Daten. Self-supervised Learning erzeugt Zielwerte aus Rohdaten, etwa aus einer bekannten künstlichen Bildrotation.
- **PCA komprimiert entlang von Richtungen maximaler Varianz.** Die so erhaltenen Richtungen hängen von der Streuung der Daten ab. Bei LDA geht es dagegen um die Trennung anhand von Klassenlabels.
- **CNNs lernen lokale Filter mit geteilten Gewichten.** Mehrere Schichten, Stride und Pooling vergrößern das rezeptive Feld. Pooling macht die Ausgabe weniger empfindlich gegenüber kleinen Positionsänderungen und reduziert die räumliche Auflösung.

**PCA und Eigenfaces** (PDF-S. 12–25)

1. Lege die Trainingsbilder als gleich lange Vektoren ab. Berechne das mittlere Bild $\mu$ und subtrahiere es von allen Bildvektoren.
2. Bestimme die Eigenvektoren der Kovarianzmatrix der zentrierten Daten. Bei $n$ Bildvektoren als Zeilen von $X_c$ lautet die Stichprobenkovarianz $X_c^\top X_c/(n-1)$. Die Normierung skaliert die Eigenwerte, lässt die Eigenrichtungen aber gleich.
3. Sortiere nach absteigenden Eigenwerten und speichere die ersten $K$ Eigenvektoren als Spalten von $V_K$. Im Beispiel sind das die Eigenfaces.
4. Projiziere jedes Gesicht auf $a=V_K^\top(x-\mu)$. Für eine Rekonstruktion nutze $\hat x=\mu+V_Ka$. Zur Erkennung suche den nächsten Trainingsvektor im selben Merkmalsraum. Abweichende Beleuchtung oder Pose können die Distanzen stark verändern.

**Ein CNN trainieren und testen** (PDF-S. 26–46)

1. Teile die Daten in Training, Validierung und Test. Fitte die Modellparameter auf Training und entscheide Hyperparameter anhand der Validierung.
2. Schiebe lernbare Filter über die Eingabe. Jeder Filter reicht über alle Eingangskanäle und erzeugt eine Feature Map. Bei $K$ Filtern entstehen $K$ Ausgabekanäle.
3. Wende Aktivierungen wie $\operatorname{ReLU}(z)=\max(0,z)$ an. Pooling oder Stride können räumlich verkleinern. Der Klassifikationskopf berechnet Klassen-Scores.
4. Berechne einen Loss, ermittle Gradienten per Backpropagation und aktualisiere die Gewichte. Werte das ausgewählte Modell abschließend auf dem Testset aus.

**Wichtige Metriken**

- **Erklärte PCA-Varianz** für $K$ Komponenten ist $\sum_{j=1}^K\lambda_j/\sum_j\lambda_j$. Haben die Eigenwerte beispielsweise die Werte 5, 3 und 2, erklären zwei Komponenten 80 % der Gesamtvarianz.
- **Least Squares und MSE.** Lineare Regression passt $\hat y=w^\top x+b$ durch Minimierung von $\sum_i(y_i-\hat y_i)^2$ an. Der MSE teilt die Summe durch die Anzahl der Beispiele und hat denselben Minimierer.
- **Accuracy und Kreuzentropie · Ergänzung.** Accuracy zählt richtige Klassenentscheidungen. Die Kreuzentropie $-\log p_y$ für die wahre Klasse bewertet auch die zugewiesene Wahrscheinlichkeit. Sie bestraft eine sehr selbstsichere falsche Vorhersage besonders stark.

*Folien · Lernarten S. 7–11, PCA S. 12–25, Regression und CNNs S. 26–46.* [VL 4](VL_Slides/Lec4_Machine_Learning.pdf)

## 5 · Merkmalsextraktion

**Kernaussagen**

- **Detektor und Deskriptor lösen zwei Teilaufgaben.** Der Detektor wählt wiedererkennbare Positionen. Der Deskriptor macht ihre Umgebung vergleichbar. Das ist unter anderem für Registrierung und Mehrbildrekonstruktion wichtig.
- **SIFT sucht Merkmale im Orts- und Skalenraum.** Die ermittelte Skala und die Hauptorientierung dienen als Bezugssystem für den Deskriptor.
- **CNN-Features werden aus Beispielen gelernt.** Frühe Schichten reagieren oft auf Farbe, Kanten oder Frequenzen. Tiefere Schichten kombinieren diese Hinweise zu größeren Mustern und Objekthinweisen. Die Folien illustrieren das an AlexNet und nutzen VGG-Features als Beispiel für Bildfusion.

**SIFT Schritt für Schritt** (PDF-S. 18–20)

1. Glätte das Bild auf mehreren Skalen. Subtrahiere benachbarte Gaußebenen zur Difference of Gaussians (DoG), die eine skalenabhängige Laplace-Antwort approximiert.
2. Suche lokale Maxima und Minima in $x$, $y$ und in der Skalenrichtung. Ein Kandidat wird mit Nachbarn in seiner eigenen und den beiden angrenzenden Skalenebenen verglichen.
3. Verwerfe schwach kontrastierte Kandidaten. Im vollständigen SIFT-Verfahren werden außerdem instabile Antworten entlang von Kanten verworfen.
4. Bilde um den Punkt ein Histogramm lokaler Gradientenrichtungen und weise eine dominante Orientierung zu. Das normiert das Bezugssystem bei Bildrotationen.
5. Teile die ausgerichtete Umgebung in $4\times4$ Zellen. Bilde für jede Zelle ein Histogramm aus 8 Orientierungs-Bins. Die verketteten und normalisierten Histogramme ergeben $16\times8=128$ Werte.
6. Vergleiche Deskriptoren zwischen Bildern. Ein Distanzverhältnis kann mehrdeutige Zuordnungen entfernen. Für die geometrische Konsistenz kann anschließend die Mehrbildgeometrie aus VL 9 verwendet werden.

**Wichtige Metriken**

- **Top-5-Fehler** ist der Anteil der Bilder, bei denen das richtige Label unter den fünf höchsten Scores fehlt. Top-1 berücksichtigt nur den höchsten Score.
- **L2-Distanz und Ratio Test · Ergänzung.** Für einen Deskriptor seien $d_1$ und $d_2$ die Distanzen zum besten und zweitbesten Treffer. Ein kleines Verhältnis $d_1/d_2$ zeigt, dass der beste Kandidat klar vor dem zweitbesten liegt. Das hilft bei wiederholten Texturen. Ein niedrigerer Schwellwert liefert üblicherweise weniger Matches.

*Folien · Rolle und Arten von Features S. 8–17, SIFT S. 18–21, CNN-Features und Top-5-Fehler S. 23–31.* [VL 5](VL_Slides/Lec5_Feature_Extraction.pdf)

## 6 · Segmentierung

**Kernaussagen**

- **Semantische Segmentierung weist jedem Pixel eine Klasse zu.** Instanzsegmentierung trennt einzelne Objekte derselben Klasse. Panoptische Segmentierung kombiniert eine vollständige semantische Karte mit Instanz-IDs für zählbare Objekte.
- **Clustering wirkt in einem Merkmalsraum, Fitting in einem Modellraum.** K-Means gruppiert ähnliche Merkmalsvektoren, Graph-Verfahren nutzen Paarbeziehungen und Hough sucht gut gestützte geometrische Parameter.
- **U-Net verbindet Kontext und Ortsdetails.** Der Encoder reduziert Auflösung für mehr Kontext. Der Decoder vergrößert die Feature Maps und erhält über Skip Connections räumlich feinere Encoder-Features.

**K-Means für Bildpixel** (PDF-S. 12–14)

1. Verwende pro Pixel etwa RGB oder RGB plus $(x,y)$ als Merkmale. Die Skalierung der Koordinaten bestimmt, wie stark räumliche Nähe zählt.
2. Initialisiere $K$ Zentren und ordne jeden Pixel dem nächsten Zentrum zu.
3. Setze jedes Zentrum auf den Mittelwert seiner Gruppe. Initialisiere leere Cluster neu.
4. Wiederhole Zuweisung und Aktualisierung bis zur Stabilisierung. Verschiedene Initialisierungen können zu verschiedenen Lösungen führen. Die Gruppennummern erhalten dabei keine semantischen Namen.

**Graph-Clustering und Hough-Transformation** (PDF-S. 15–20)

1. Für Graph-Clustering repräsentierst du Pixel als Knoten und gewichtest Kanten nach Ähnlichkeit. In der Variante der Folien maximiert ein normierter Zuordnungsvektor $w$ den Ausdruck $w^\top Aw$ für die Affinitätsmatrix $A$.
2. Bestimme dominante Eigenvektoren. Die Folien skizzieren, $Aw$ zu schwellen, zugeordnete Knoten aus der Matrix auszublenden und den Vorgang für weitere Cluster zu wiederholen.
3. Für die Hough-Transformation bestimmst du zuerst Kantenpixel. Jeder Kantenpixel stimmt für Geraden ab, die durch ihn gehen, etwa im Parameterraum $\rho=x\cos\theta+y\sin\theta$.
4. Suche Maxima im Akkumulator und wandle deren Parameter zurück in Geraden im Bild. So lassen sich auch teilweise unterbrochene Linien finden.

**U-Net für semantische Segmentierung** (PDF-S. 21–31)

1. Kodiere das Eingabebild mit Faltungen und Downsampling.
2. Vergrößere die Feature Maps im Decoder stufenweise. Kombiniere auf jeder Stufe die Decoder-Features mit den räumlich passenden Encoder-Features, typischerweise durch Konkatenation.
3. Erzeuge durch eine $1\times1$-Faltung pro Pixel einen Score je Klasse. Wähle die höchste Klasse per Argmax. Trainiert wird mit Bild-Masken-Paaren.

**Metriken · Ergänzung**

| Maß | Formel und Interpretation |
|---|---|
| K-Means-Zielfunktion | $\sum_i\lVert x_i-\mu_{c_i}\rVert_2^2$. Misst die Streuung um die Zentren. Beim Vergleich verschiedener $K$ sinkt das Minimum mit mehr Zentren. |
| Pixel Accuracy | Korrekte Pixel geteilt durch alle ausgewerteten Pixel. Bei viel Hintergrund können verfehlte kleine Klassen im Mittel untergehen. |
| IoU und mIoU | Für eine Klasse $\mathrm{IoU}=TP/(TP+FP+FN)$. mIoU mittelt die Klassen-IoUs gemäß Auswertungsprotokoll. |
| Dice | $2TP/(2TP+FP+FN)$. Dice entspricht für eine binäre Maske dem F1-Wert. Bei $TP=60$, $FP=20$ und $FN=20$ beträgt der IoU-Wert $0{,}60$ und der Dice-Wert $0{,}75$. |

*Folien · Typen S. 5–7, Clustering und Fitting S. 12–20, CNNs und U-Net S. 21–31.* [VL 6](VL_Slides/Lec6_Segmentation.pdf)

## 7 · Optical Flow

**Kernaussagen**

- **Optical Flow ist die scheinbare 2D-Bewegung im Bild.** Ein Vektor $(u,v)$ verbindet eine Position im ersten Frame mit ihrer geschätzten Position im zweiten Frame. Spärlicher Fluss wird nur an ausgewählten Stellen berechnet, dichter Fluss an jeder Pixelposition.
- **Helligkeitskonstanz und kleine Verschiebungen ergeben eine lineare Nebenbedingung.** Zwei Bewegungskomponenten stehen einer Gleichung pro Pixel gegenüber. An einer einzelnen geraden Kante ist die Tangentialkomponente unbestimmt. Das ist das Aperturproblem.
- **Lucas–Kanade nimmt lokal gemeinsamen Fluss an.** Horn–Schunck koppelt über das ganze Bild Datenpassung und Glattheit. Bewegungsgrenzen, Verdeckungen und wechselnde Beleuchtung können beide Ansätze aus dem Tritt bringen.

**Flussgleichung und Lucas–Kanade** (PDF-S. 23–33)

1. Setze Helligkeitskonstanz voraus: $I(x+u,y+v,t+1)\approx I(x,y,t)$.
2. Entwickle den Term für kleine Verschiebungen linear. Es folgt $I_xu+I_yv+I_t\approx0$, wobei $I_t$ die zeitliche Intensitätsänderung ist.
3. Nimm in einem Fenster um den Punkt für alle Pixel dasselbe $(u,v)$ an. Bei $5\times5$ Pixeln erhältst du 25 Gleichungen. Setze die Gradienten $(I_x,I_y)$ als Zeilen in $A$ und $-I_t$ in $b$.
4. Löse $\min_{u,v}\lVert A(u,v)^\top-b\rVert_2^2$. An einer Ecke enthält $A$ Gradienten in mehreren Richtungen. In flachen Bereichen oder entlang einer geraden Kante ist die Schätzung schlecht konditioniert.
5. Nutze bei größerer Bewegung eine Gaußpyramide. Schätze zuerst auf der gröbsten Ebene, skaliere Flussfeld und Verschiebungswerte zur feineren Ebene, warpe den zweiten Frame zur ersten Ansicht und schätze dort die Restverschiebung.

**Horn–Schunck** (PDF-S. 34–38)

1. Berechne die Bildgradienten für das Paar und starte etwa mit Nullfluss.
2. Baue einen Datenterm aus $(I_xu+I_yv+I_t)^2$ pro Pixel. Der Glattheitsterm bestraft quadratische Flussdifferenzen zwischen Nachbarn.
3. Minimiere die Summe aus Datenterm und $\lambda$-gewichtetem Glattheitsterm für das gesamte Feld, etwa mit iterativen Aktualisierungen aus Nachbarschaft und lokalem Residuum. Großes $\lambda$ glättet stärker und kann Bewegungsgrenzen verwischen.

**FlowNet** ersetzt das explizite Lösen durch ein gelerntes Netz. FlowNetS verarbeitet beide RGB-Bilder gemeinsam. FlowNetCorr extrahiert zunächst getrennte Features und vergleicht sie über eine Korrelationsschicht. Beide sagen ein Flussfeld vorher. (PDF-S. 39–41)

**Metriken · Ergänzung**

- **Endpoint Error (EPE)** ist der euklidische Abstand zwischen geschätztem und wahrem Flussvektor in Pixeln. Für $(4,3)$ statt $(1,-1)$ beträgt er $\sqrt{3^2+4^2}=5$ px. Gemittelt wird über gültige Referenzpixel.
- **Eigenwerte von $A^\top A$** zeigen die lokale Bestimmbarkeit. Zwei ausreichend große Eigenwerte stützen beide Komponenten. Das ist eine Zuverlässigkeitskenngröße des Fensters.
- **Photometrisches Residuum nach Warping** misst Farbabgleich. Auch bei richtigem Fluss kann es beispielsweise an einer Verdeckung groß sein.

*Folien · Definition und Flussgleichung S. 17–28, Lucas–Kanade S. 29–33, Horn–Schunck und FlowNet S. 34–41.* [VL 7](VL_Slides/Lec7_Optical_Flow.pdf)

## 8 · Objektdetektion

**Kernaussagen**

- **Detektion liefert eine variable Zahl klassifizierter Boxen.** Die Lokalisierung wird als Regression behandelt. Im Ein-Objekt-Beispiel kombinieren die Folien einen Klassifikationsloss mit einem Box-Loss.
- **R-CNN, Fast R-CNN und Faster R-CNN unterscheiden sich darin, wie sie Features und Vorschläge berechnen.** R-CNN führt das CNN pro vorgeschlagener Region aus. Fast R-CNN nutzt eine gemeinsame Feature Map. Faster R-CNN lernt zusätzlich die Vorschläge mit einem Region Proposal Network (RPN).
- **YOLO ist ein einstufiger Detektor.** Ein gemeinsamer Vorwärtslauf erzeugt Boxen und Klassenscores. Mask R-CNN ergänzt Boxdetektion dagegen um eine Maske pro erkannter Instanz.

**Faster R-CNN und Region Proposal Network** (PDF-S. 17–29)

1. Verarbeite das ganze Bild einmal mit dem Backbone und erzeuge eine Feature Map.
2. Lege pro Position mehrere Anchor-Boxen mit unterschiedlichen Größen und Seitenverhältnissen zugrunde. Das RPN schätzt für jede Anchor-Box Objektwahrscheinlichkeit und vier Box-Korrekturen.
3. Wandle die besten korrigierten Boxen in Regions of Interest (RoIs) um. Die erste Stufe schlägt Regionen vor, die irgendein Objekt enthalten könnten.
4. Extrahiere pro RoI räumlich passende Features aus der gemeinsamen Feature Map. Der zweite Kopf sagt Klasse und verfeinerte Box voraus. Für Mask R-CNN kommt ein Maskenkopf hinzu.

**YOLO und Non-Maximum Suppression** (PDF-S. 31–36)

1. Das in der VL verwendete YOLOv1-Beispiel arbeitet mit einem Gitter. Für die Zuweisung eines Trainingsobjekts ist die Zelle zuständig, in der dessen Mittelpunkt liegt.
2. Das Netz sagt Boxparameter, Konfidenzen und Klassenwerte voraus. Daraus entstehen bewertete Kandidaten. Details der Gitter- und Boxparametrisierung hängen von der YOLO-Version ab.
3. Filtere Kandidaten mit niedrigen Scores. Beim Vorhersagen steht keine Ground-Truth-Box zur Verfügung. Die IoU mit Ground Truth wird insbesondere für Training oder Evaluation verwendet. Bei NMS vergleichst du vorhergesagte Boxen miteinander.
4. Für klassenspezifische **NMS** behältst du die höchste Box einer Klasse und unterdrückst übrige Boxen mit hoher IoU zu ihr. Wiederhole das mit den verbleibenden Kandidaten. Überlappen verschiedene echte Objekte derselben Klasse stark, kann NMS auch korrekte Boxen unterdrücken.

Der **Vision Transformer** zerlegt das Bild in Patches, projiziert sie zu Tokens, ergänzt Positionsinformation und verarbeitet ihre Beziehungen per Self-Attention. Bei der gezeigten Bildklassifikation wird ein zusätzlicher Klassentoken für die Ausgabe verwendet. (PDF-S. 40–41)

**Wichtige Metriken**

| Maß | Formel und Interpretation |
|---|---|
| Intersection over Union (IoU) | Schnittfläche geteilt durch Vereinigungsfläche zweier Boxen. Beispielsweise ergibt Schnittfläche 60 bei Vereinigung 100 eine IoU von 0,60. |
| Precision | $TP/(TP+FP)$. Welcher Anteil der gemeldeten Treffer ist korrekt? |
| Recall | $TP/(TP+FN)$. Welcher Anteil der vorhandenen Objekte wurde gefunden? |
| Accuracy und False Positive Rate | $\mathrm{Accuracy}=(TP+TN)/(TP+TN+FP+FN)$ und $\mathrm{FPR}=FP/(FP+TN)$. Sie setzen eine definierte Menge negativer Fälle voraus. Klassische Box-Benchmarks nutzen deshalb vor allem Precision und Recall. |
| AP und mAP | Ordne Vorhersagen pro Klasse nach Score, bestimme Precision und Recall entlang dieser Liste und fasse die Kurve protokollabhängig als Average Precision (AP) zusammen. mAP mittelt über Klassen und je nach Benchmark zusätzlich über IoU-Schwellen. |

**Auswertung · Ergänzung.** Für eine Klasse und einen IoU-Schwellwert zählt ein Treffer als TP, wenn er einer passenden, noch ungenutzten Referenzbox im selben Bild zugeordnet wird. Eine zweite Box für dasselbe Objekt zählt in der einfachen Auswertung als FP. Nicht gefundene Referenzobjekte sind FN. **AP50** verwendet eine IoU-Schwelle von 0,50. Die Hauptmetrik von COCO mittelt über zehn Schwellen von 0,50 bis 0,95 in Schritten von 0,05. [Offizielles COCO-Protokoll](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/detection-eval.htm)

*Folien · Lokalisierung S. 7–16, R-CNN bis Mask R-CNN S. 17–30, YOLO S. 31–37, Metriken und ViT S. 38–41.* [VL 8](VL_Slides/Lec8_Object_Detection.pdf)

## 9 · Mehrbildgeometrie

**Kernaussagen**

- **Ein Bildpunkt definiert einen Sehstrahl.** Seine Projektion in einer zweiten Ansicht ist eine Epipolarlinie. Damit wird aus der Suche über zwei Bildachsen eine Suche entlang einer Linie. Die Epipole sind die Projektionen des jeweils anderen Kamerazentrums.
- **Essential Matrix $E$ und Fundamental Matrix $F$ kodieren die gleiche geometrische Bedingung in verschiedenen Koordinaten.** $E$ wirkt auf normierte Kamerakoordinaten, $F$ auf homogene Pixelkoordinaten.
- **Bei ideal rektifiziertem Stereo ist Tiefe invers proportional zur Disparität.** Große Disparität bedeutet geringe Tiefe. Structure-from-Motion (SfM) schätzt 3D-Punkte und Kameraposen gemeinsam aus mehreren Ansichten.

**Von der Epipolarbedingung zur Tiefe** (PDF-S. 9–34)

1. Lege die Konvention fest. Für $p_L$ und $p_R$ in Pixelkoordinaten gilt hier $p_R^\top Fp_L=0$. Damit ist $Fp_L$ die Linie rechts und $F^\top p_R$ die Linie links. Die Folien definieren die Zuordnung mit vertauschten Seiten. Für bekannte Intrinsiken gilt $F=K_R^{-\top}EK_L^{-1}$.
2. Wenn die Geometrie noch unbekannt ist, schätze $F$ aus Punktkorrespondenzen. **Ergänzung:** Beim normalisierten Acht-Punkte-Algorithmus normalisierst du die Bildkoordinaten, löst die linearen Epipolargleichungen, erzwingst Rang 2 per SVD und transformierst $F$ zurück. Benötigt werden mindestens acht geeignete Paare. Zusätzliche Paare verbessern die Schätzung bei Rauschen. RANSAC hilft bei Ausreißern.
3. Rektifiziere die Bilder, sodass korrespondierende Punkte in derselben Bildzeile liegen. Suche sie entlang der Zeile. SIFT liefert eine spärliche Menge von Matches. Lokales Stereo-Matching kann eine dichte Disparitätskarte liefern.
4. Setze $d=x_L-x_R$ und berechne $Z=fB/d$ bei gemeinsamer rektifizierter Brennweite $f$, gleicher horizontaler Hauptpunktlage und Basislinie $B$. $f$ und $d$ stehen beide in Pixeln. $Z$ hat dieselbe Längeneinheit wie $B$.

**Rechenbeispiel.** Mit $f=800$ px und $B=0{,}20$ m ergeben $d=40$ px eine Tiefe von 4 m. Bei $d=20$ px sind es 8 m. Der Begleittext auf PDF-S. 29 widerspricht seiner Formel. Die Formel zeigt die inverse Beziehung.

**Structure-from-Motion** (PDF-S. 35–40, Ablauf ergänzt)

1. Detektiere und matche Features über mehrere Ansichten. Verknüpfe konsistente Beobachtungen zu Tracks desselben Szenenpunkts.
2. Initialisiere die relative Kamerapose eines Bildpaars und trianguliere erste 3D-Punkte aus zugeordneten Sehstrahlen.
3. Füge weitere Kameras über bekannte 2D–3D-Zuordnungen hinzu und trianguliere weitere Punkte.
4. Verfeinere Kameraposen und 3D-Punkte gemeinsam im Bundle Adjustment über den Reprojektionsfehler. Eine kalibrierte SfM-Rekonstruktion hat ohne metrischen Anker eine freie globale Skala. Die Gleichungszählung der Folien liefert eine notwendige Größenordnung für die Zahl der Beobachtungen im vereinfachten Modell. Für eine stabile Lösung braucht es geeignete Kamerabewegung, passende Korrespondenzen und hinreichende Parallaxe.

**Metriken und Kenngrößen**

- **Disparität** ist die horizontale Verschiebung in Pixeln und die Eingangsgröße für Tiefe. Bei kleinem $d$ führt derselbe Pixelfehler zu größeren Tiefenfehlern. Lokal gilt $\lvert dZ/dd\rvert=fB/d^2$.
- **Reprojektionsfehler · Ergänzung.** Pixelabstand zwischen gemessenem Feature und Projektion des rekonstruierten 3D-Punkts. Er misst die Übereinstimmung der Rekonstruktion mit den Bildmessungen.
- **Disparitäts-EPE · Ergänzung.** Mittel des absoluten Fehlers $\lvert d_{pred}-d_{gt}\rvert$ über gültige Pixel. Bei der skalaren Disparität reduziert sich der Vektorabstand aus VL 7 auf eine Betragsdifferenz.

*Folien · Epipolargeometrie und Rektifizierung S. 9–20, Tiefe und Disparität S. 21–34, SfM S. 35–41.* [VL 9](VL_Slides/Lec9_Multi-View_Geometry.pdf)

## 10 · 3D Vision

**Kernaussagen**

- **Ein Einzelbild hat eine Skalen-Tiefen-Mehrdeutigkeit.** Ein kleines nahes Objekt und ein entsprechend größeres fernes Objekt können gleich aussehen. Schattierung oder Defokus liefern Hinweise, setzen aber Annahmen über Licht, Oberfläche oder Optik voraus.
- **Die 3D-Repräsentation legt fest, was direkt verfügbar ist.** Eine Tiefenkarte zeigt die sichtbare Oberfläche je Pixel. Voxel, Punktwolken, Meshes und implizite Felder speichern unterschiedliche Informationen über Form und Topologie.
- **NeRF lernt ein Strahlungsfeld aus Bildern mehrerer Ansichten.** Volumenrendering kombiniert Dichte und blickrichtungsabhängige Farbe entlang jedes Sehstrahls. So lassen sich neue Ansichten rendern.

| Darstellung | Was gespeichert oder vorhergesagt wird |
|---|---|
| Tiefenkarte und Normalen | Ein Tiefenwert pro Pixel oder ein Einheitsvektor senkrecht zur Oberfläche. RGB plus Tiefe ergibt RGB-D. Aus kalibrierter Tiefe lassen sich Oberflächenpunkte und lokale Normalen ableiten. |
| Voxel | Belegung in einem $V\times V\times V$-Raster. Der Speicher steigt kubisch mit der Rasterauflösung. Das Folienbeispiel trainiert mit binärer Kreuzentropie pro Voxel. |
| Punktwolke | Ungeordnete 3D-Punkte ohne direkte Flächenverbindungen. |
| Mesh | Vertices und Flächen, oft Dreiecke. Detaillierte Regionen können mehr Dreiecke erhalten. |
| Implizite Oberfläche | Eine Funktion über 3D-Koordinaten. Bei einer Signed Distance Function (SDF) gibt der Betrag den Oberflächenabstand an und die Nullmenge die Oberfläche. Das Vorzeichen kodiert innen oder außen. |

**Monokulare Tiefenschätzung** (PDF-S. 11–17)

1. Gib ein RGB-Bild in ein Netz ein und lasse eine Tiefenkarte vorhersagen. Das Folienbeispiel optimiert im Log-Tiefenraum.
2. Vergleiche Vorhersage und Referenz auf gültigen Pixeln mit positiver Tiefe. Definiere $e_i=\log z_i-\log\hat z_i$.
3. Für den Log-Tiefenfehler mit Berücksichtigung der globalen Skala mittle $e_i^2$. Für die vollständig skaleninvariante Variante zentriere die Differenzen und mittle $(e_i-\bar e)^2$. Multipliziert man alle Vorhersagen mit derselben positiven Konstante, verschieben sich alle $e_i$ gleich und dieser gemeinsame Offset fällt beim Zentrieren weg.

**Formelkorrektur zu PDF-S. 15.** Die Folie addiert einen Offset $\alpha$, gibt ihn aber mit demselben Vorzeichen wie $\bar e$ an. Bei dieser Fehlerdefinition muss der addierte Offset $\alpha=-\bar e$ sein. Für wahre Tiefen $(2,4)$ m und Schätzungen $(4,8)$ m ist der skaleninvariante Fehler damit null. [Eigen, Puhrsch und Fergus, Abschnitt 3](https://papers.nips.cc/paper/5539-depth-map-prediction-from-a-single-image-using-a-multi-scale-deep-network.pdf#page=4)

**NeRF und Volumenrendering** (PDF-S. 29–46)

1. Nimm mehrere RGB-Bilder mit bekannten oder zuvor geschätzten Kameraposen. Leite für ein Pixel den Strahl $r(t)=o+td$ aus Kameraursprung $o$ und Richtung $d$ ab.
2. Ziehe Stützstellen entlang des Strahls. Das Netz liefert pro Ort $p$ die nichtnegative Volumendichte $\sigma(p)$ und pro Ort und Richtung die Farbe $c(p,d)$.
3. Berechne pro Intervall der Länge $\Delta_i$ die Opazität $\alpha_i=1-\exp(-\sigma_i\Delta_i)$. Setze die Transmittanz bis zur Stützstelle als $T_i=\prod_{j<i}(1-\alpha_j)$. Dichte weiter vorn reduziert also den Beitrag weiter hinten.
4. Summiere die Farbanteile zu $\hat C(r)=\sum_iT_i\alpha_i c_i$, gegebenenfalls mit dem verbleibenden Hintergrundanteil. Vergleiche die gerenderte Farbe mit der aufgenommenen Pixelfarbe und trainiere das Feld durch den differenzierbaren Renderer.
5. Erzeuge zur Synthese für eine neue Kamera wieder Strahlen und rendere sie mit dem gelernten Feld.

**Wichtige Metriken**

| Maß | Bedeutung |
|---|---|
| Log-MSE und skaleninvarianter Fehler | Log-MSE bewertet pro Pixel das Verhältnis zwischen Vorhersage und Referenztiefe und reagiert auf einen globalen Skalenfehler. Zentrierter Log-MSE ignoriert einen globalen Skalenfaktor und bewertet damit relative Tiefenverhältnisse. Kleinere Werte sind besser. |
| Normalen-Winkelfehler | Für normierte Vektoren $n,\hat n$ gilt $\theta=\arccos(\operatorname{clip}(n^\top\hat n,-1,1))$. Gleiche Normalen haben 0°. Der Kosinus selbst ist eine Ähnlichkeit, bei der ein größerer Wert besser ist. |
| Voxel-IoU · Ergänzung | Schnittmenge der belegten Voxel geteilt durch ihre Vereinigung. Bewertet eine diskrete Form auf einer festgelegten Rasterauflösung. |
| Chamfer Distance · Ergänzung | Für jede Punktwolke mittelt man die Distanz ihrer Punkte zum jeweils nächsten Punkt in der anderen Wolke und addiert beide Richtungen. Häufig werden quadrierte Distanzen verwendet. Kleine Werte zeigen gute geometrische Nähe. |
| PSNR · Ergänzung | Vergleicht gerenderte mit echten Bildern einer Ansicht über die Pixelfehler aus VL 3. Ein hoher Wert alleine belegt keine genaue 3D-Geometrie. |

*Folien · Tiefen- und Normalenschätzung S. 8–17, 3D-Repräsentationen S. 18–28, Volumenrendering und NeRF S. 29–46.* [VL 10](VL_Slides/Lec10_3D_Vision.pdf)

## 11 · Trends in Computer Vision

**Kernaussagen**

- **Generative Modelle können inverse Probleme unterstützen.** Die Folien nennen VAEs, GANs und Diffusionsmodelle sowie Anwendungen wie Super-Resolution, Rekonstruktion aus wenigen Messungen und Synthese neuer Ansichten. Ein plausibles Ergebnis kann Details enthalten, die durch die Messung schwach oder gar nicht gestützt sind.
- **Generalisierung zeigt sich auf neuen Daten.** Die Folien illustrieren Schwächen anhand von Objekten außerhalb bekannter Kategorien und kleinen oder verdeckten Personen. Ein guter Durchschnittswert kann Schwächen für bestimmte Klassen oder Szenen verdecken.
- **Multimodale Modelle verbinden Bild und Sprache.** Die Vorlesung zeigt Beispiele für Boxen, Masken, Tiefenhinweise und neue Ansichten. Eine verbal schlüssige Antwort oder optisch überzeugende Ausgabe garantiert keine räumlich korrekte Lösung. Neurosymbolische Ansätze ergänzen gelernte Verfahren durch explizite Regeln oder Modelle. Agentische Ansätze sehen Schritte wie Planung, Werkzeugwahl und Rückmeldung vor.
- **Video ergänzt die räumliche um eine zeitliche Dimension.** 3D-CNNs, rekurrente Netze und Transformer können mehrere Frames gemeinsam verarbeiten. In der Bildaufnahme erweitert die Aggregation mehrerer Bilder die nutzbare Information, etwa für HDR, Rauschunterdrückung oder Panoramen. Ereigniskameras reagieren stattdessen asynchron auf lokale Helligkeitsänderungen.

**Ein inverses Bildproblem lösen · Beispiel Super-Resolution** (PDF-S. 4–8, Ablauf ergänzt)

1. Formuliere den Vorwärtsprozess. Das hochaufgelöste Bild wird etwa durch Unschärfe, gröbere Abtastung und Rauschen zur beobachteten Aufnahme.
2. Schätze das hochaufgelöste Bild mit einem Bildprior oder einem gelernten generativen Modell. Viele hochaufgelöste Kandidaten können zur selben Messung passen.
3. Überprüfe, ob der geschätzte Kandidat nach Anwendung des Vorwärtsprozesses zur Messung passt. Prüfe bei verfügbaren Referenzen auch die rekonstruierten Details.

**Self-supervised Vision und Ereigniskameras** (PDF-S. 9–10, 37–39)

1. Für Self-supervision erzeuge ein Ziel aus dem Bild oder Video selbst, etwa künstlich maskierte Patches. Trainiere ein Netz, die fehlende Information aus dem sichtbaren Kontext vorherzusagen. Bewerte die so gelernten Features anschließend in einer Zielaufgabe.
2. Bei einer Ereigniskamera löst ein Pixel bei hinreichender Änderung der Log-Helligkeit ein Ereignis mit Position, Zeitstempel und Polarität aus. Sammle für bildbasierte Verfahren beispielsweise Ereignisse in Zeitfenstern oder verarbeite sie als Ereignisstrom. Statische Bereiche ohne Helligkeitsänderung erzeugen kaum neue Ereignisse.

**Metriken und Auswertung · Ergänzung**

- **Generalisierung:** Verwende dieselbe Aufgabenmetrik auf regulären Testdaten und auf getrennten Bedingungen, etwa kleinen, verdeckten oder unbekannten Objekten. Detektion misst man zum Beispiel mit AP, Segmentierung mit mIoU und Tiefenschätzung mit Tiefenfehlern.
- **Inverse Probleme:** Vergleiche bei Referenzdaten etwa PSNR und prüfe zusätzlich relevante Strukturen. Das **Messresiduum** $\lVert A(\hat x)-y\rVert$ vergleicht die simulierte Messung der Rekonstruktion mit der tatsächlichen Messung. Kleine Residuen zeigen Messkonsistenz. Mehrere verschiedene Rekonstruktionen können diese Bedingung gleichzeitig erfüllen.
- **Forschungsbeispiel der VL:** PDF-S. 36 zeigt die Sichtbarkeit über die Zeit sowie einen normalisierten Mittelwert als Vergleichsgröße. Das modellbasierte Verfahren erzielt in der gezeigten Versuchsreihe höhere Werte als die beiden anderen verglichenen Ansätze. Das Ergebnis gilt für den dargestellten Versuchsaufbau.

*Folien · generative und sequenzbasierte Beispiele S. 4–10, Generalisierung S. 11–15, multimodale und agentische Ansätze S. 16–36, Bildaufnahme S. 37–40.* [VL 11](VL_Slides/Lec11_Trends_in_Computer_Vision.pdf)

## 12 · Q&A und Kursabschluss

**Kernaussagen**

- **Die Abschlussfolien bündeln Feedback, Projektoptionen und Prüfungsorganisation des Kurses 2025/26.** Die Fragerunde und die Kursübersicht schließen die Foliensammlung ab.
- **Assignment 4 wurde im Feedback überwiegend als passend schwierig bewertet.** Die Folie nennt 270 Abgaben, 62 Rückmeldungen und eine durchschnittliche Bearbeitungszeit von 6,25 Stunden. Die Rückmeldungen bilden einen Teil der Abgaben ab.
- **Die Prüfungshinweise beziehen sich auf den damaligen Termin.** Die Folie nennt für den 27.01.2026 eine Closed-Book-Prüfung in Moodle mit 20 Fragen in 60 Minuten und weist auf die begrenzte Raumkapazität in Wien hin.

**Kursweiter Rechenweg · Wiederholung zu VL 2, 5 und 9**

Die Q&A-Folien enthalten keine neuen Algorithmen. An einem Stereo-Beispiel lassen sich mehrere Kapitel gemeinsam wiederholen.

1. Kalibriere die Kameras und entzerre die Bilder. Ein kleiner Reprojektionsfehler zeigt, wie gut die projizierten Schachbrettecken mit den gemessenen Ecken übereinstimmen.
2. Beschreibe markante Punkte per SIFT und suche passende Punkte in beiden Bildern. Die Epipolarbedingung schränkt die Kandidaten ein.
3. Lies nach der Rektifizierung bei einem Match die Disparität ab und berechne $Z=fB/d$. Prüfe abschließend mit der zur Ausgabe passenden Metrik, etwa Disparitäts-EPE in Pixeln oder metrischem Tiefenfehler in Metern.

**Kennzahlen der Folien**

Die Rückmeldequote beträgt $62/270\approx23\,\%$. Die ausgewiesenen 6,25 Stunden sind ein Mittelwert und geben keinen Aufschluss über die Streuung. Die übrigen technischen Metriken stammen aus den jeweiligen Fachkapiteln.

*Folien · Assignment-Feedback S. 4, Projekte S. 5, Prüfung und Fragerunde S. 6–7, Kursübersicht S. 8.* [VL 12](VL_Slides/Lec12_QA.pdf)

## Metriken auf einen Blick

| Art der Ausgabe | Metrik | Worauf du beim Interpretieren achtest |
|---|---|---|
| Bildlabel | Accuracy, Top-5-Fehler | Stichprobe, Klassenverteilung und Zahl der erlaubten Treffer |
| Maske | IoU, mIoU, Dice | Pro Klasse oder pro Bild gemittelt, Behandlung des Hintergrunds |
| Mehrere Boxen | Precision, Recall, AP, mAP | Klassen, IoU-Schwellen, eindeutige Matches und Benchmark |
| Pixelbewegung | EPE | Abweichung des Vektors in Pixeln, Maske gültiger Referenzpunkte |
| Stereo und Kamerapose | Disparitäts-EPE, Reprojektionsfehler | Beide in Pixeln, mit unterschiedlicher Bedeutung |
| Tiefenkarte | Metrischer oder skaleninvarianter Fehler | Absolute Größe und relative Tiefenverhältnisse sind unterschiedliche Ziele |
| Normalen und 3D-Form | Winkelfehler, Voxel-IoU, Chamfer Distance | Orientierung, Rasterauflösung oder Punktabtastung |
| Restauriertes oder gerendertes Bild | MSE, PSNR | Intensitätsskala und gemeinsame Referenzansicht |
