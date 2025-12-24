
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle
import os
from dataclasses import dataclass
from typing import Optional
import logging
import time
from datetime import datetime

# Налаштування логування
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Результат класифікації звернення"""
    service: str
    confidence: float
    all_scores: dict[str, float]
    needs_moderation: bool


class CitizenRequestClassifier:
    """Класифікатор звернень громадян на основі семантичної схожості"""
    
    def __init__(
        self, 
        model_name: str = 'intfloat/multilingual-e5-large',
        services: Optional[dict[str, str]] = None,
        cache_path: Optional[str] = None,
        confidence_threshold: float = 0.80
    ):
        """
        Ініціалізація класифікатора.
        
        Args:
            model_name: Назва моделі для ембедінгів
            services: Словник {назва_служби: опис}. Обов'язковий параметр.
            cache_path: Шлях для кешування ембедінгів
            confidence_threshold: Поріг впевненості для автоматичної класифікації
        
        Raises:
            ValueError: Якщо services не вказано або порожній
        """
        if not services:
            raise ValueError("Служби обов'язкові. Отримайте їх з бекенду перед створенням класифікатора.")
        
        self.model_name = model_name
        self.services = services
        self.cache_path = cache_path
        self.confidence_threshold = confidence_threshold
        
        self.model: Optional[SentenceTransformer] = None
        self.service_embeddings: dict[str, np.ndarray] = {}
        
    def load_model(self) -> None:
        """Завантажує модель та створює ембедінги служб"""
        start_time = time.time()
        logger.info(f"Завантаження моделі {self.model_name}...")
        
        try:
            self.model = SentenceTransformer(self.model_name)
            load_time = time.time() - start_time
            logger.info(f"Модель завантажено за {load_time:.2f} секунд")
        except Exception as e:
            logger.error(f"Помилка завантаження моделі {self.model_name}: {e}", exc_info=True)
            raise
        
        # Спробувати завантажити з кешу
        if self.cache_path and os.path.exists(self.cache_path):
            cache_size = os.path.getsize(self.cache_path) / (1024 * 1024)  # MB
            logger.info(f"Перевірка кешу: {self.cache_path} ({cache_size:.2f} MB)")
            
            try:
                with open(self.cache_path, 'rb') as f:
                    cached = pickle.load(f)
                    cached_hash = cached.get('services_hash')
                    current_hash = hash(frozenset(self.services.items()))
                    
                    logger.debug(f"Хеш кешу: {cached_hash}, поточний хеш: {current_hash}")
                    
                    # Перевіряємо чи кеш актуальний
                    if cached_hash == current_hash:
                        cached_embeddings = cached.get('embeddings', {})
                        if set(cached_embeddings.keys()) == set(self.services.keys()):
                            self.service_embeddings = cached_embeddings
                            logger.info(f"✅ Ембедінги завантажено з кешу ({len(self.service_embeddings)} служб)")
                            return
                        else:
                            logger.warning("Кеш неактуальний: список служб у кеші не співпадає з поточним")
                    else:
                        logger.warning(f"Кеш неактуальний: хеші не співпадають (кеш: {cached_hash}, поточний: {current_hash})")
            except Exception as e:
                logger.warning(f"Помилка при завантаженні кешу: {e}. Створюємо нові ембедінги.")
        
        # Створюємо нові ембедінги
        logger.info("Створення нових ембедінгів для служб...")
        self._create_service_embeddings()
        
        # Зберігаємо в кеш
        if self.cache_path:
            self._save_cache()
        
        total_time = time.time() - start_time
        logger.info(f"Ініціалізація класифікатора завершена за {total_time:.2f} секунд")
    
    def _create_service_embeddings(self) -> None:
        """
        Створює ембедінги для всіх служб.
        
        Розбиває keywords по ';' і створює окремі ембедінги для кожного прикладу.
        Використовує префікс "passage: " згідно з документацією multilingual-e5-large.
        Ембедінги нормалізуються для правильної роботи косинусної схожості.
        """
        if self.model is None:
            raise RuntimeError("Модель не завантажена. Викличте load_model() спочатку")
        
        if not self.services:
            logger.warning("Список служб порожній, ембедінги не створюються")
            return
        
        start_time = time.time()
        logger.info(f"Створення ембедінгів для {len(self.services)} служб...")
        
        try:
            # Розбиваємо keywords по ';' для кожної служби
            # Кожен приклад отримує окремий ембедінг для кращої точності
            all_texts = []
            text_to_service = []  # Маппінг індекс тексту -> назва служби
            
            for service_name, description in self.services.items():
                # Розбиваємо по ';' та очищаємо
                examples = [ex.strip() for ex in description.split(';') if ex.strip()]
                
                if not examples:
                    # Якщо немає прикладів, використовуємо весь опис
                    examples = [description]
                
                for example in examples:
                    all_texts.append(f"passage: {example}")
                    text_to_service.append(service_name)
            
            logger.info(f"Розбито на {len(all_texts)} прикладів для {len(self.services)} служб")
            
            # Логуємо приклади текстів (для відлагодження)
            if logger.isEnabledFor(logging.DEBUG):
                for i, (text, service) in enumerate(zip(all_texts[:5], text_to_service[:5])):
                    logger.debug(f"Приклад для '{service}': {text[:80]}...")
            
            # Створюємо ембедінги для всіх прикладів одночасно
            embeddings = self.model.encode(all_texts, normalize_embeddings=True, show_progress_bar=len(all_texts) > 20)
            
            # Групуємо ембедінги по службах (список векторів для кожної служби)
            self.service_embeddings.clear()
            for i, (embedding, service_name) in enumerate(zip(embeddings, text_to_service)):
                if service_name not in self.service_embeddings:
                    self.service_embeddings[service_name] = []
                self.service_embeddings[service_name].append(embedding)
            
            # Конвертуємо списки в numpy масиви для швидшого пошуку
            for service_name in self.service_embeddings:
                self.service_embeddings[service_name] = np.array(self.service_embeddings[service_name])
            
            elapsed_time = time.time() - start_time
            total_examples = sum(len(embs) for embs in self.service_embeddings.values())
            logger.info(f"✅ Створено {total_examples} ембедінгів для {len(self.service_embeddings)} служб за {elapsed_time:.2f} секунд")
            
        except Exception as e:
            logger.error(f"Помилка створення ембедінгів: {e}", exc_info=True)
            raise
    
    def _save_cache(self) -> None:
        """Зберігає ембедінги в кеш"""
        cache_data = {
            'services_hash': hash(frozenset(self.services.items())),
            'embeddings': self.service_embeddings
        }
        with open(self.cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        logger.info(f"Ембедінги збережено в кеш: {self.cache_path}")
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Обчислює косинусну схожість між двома нормалізованими векторами.
        
        Оскільки вектори нормалізовані (normalize_embeddings=True),
        косинусна схожість дорівнює скалярному добутку.
        """
        # Для нормалізованих векторів: cos(θ) = dot(v1, v2) / (||v1|| * ||v2||) = dot(v1, v2)
        return float(np.dot(vec1, vec2))
    
    def _compute_scores(self, text_embedding: np.ndarray) -> dict[str, float]:
        """
        Обчислює схожість тексту з усіма службами.
        
        Для кожної служби знаходить максимальну схожість серед всіх її прикладів.
        Це дозволяє точніше класифікувати звернення, бо шукається найближчий приклад.
        """
        scores = {}
        for service_name, service_embeddings in self.service_embeddings.items():
            # service_embeddings - масив ембедінгів для всіх прикладів служби
            # Обчислюємо схожість з усіма прикладами і беремо максимум
            similarities = np.dot(service_embeddings, text_embedding)
            scores[service_name] = float(np.max(similarities))
        return scores
    
    def _create_result(self, scores: dict[str, float]) -> ClassificationResult:
        """
        Створює ClassificationResult з обчислених scores.
        
        Визначає потребу модерації на основі:
        1. Порогу впевненості (confidence_threshold)
        2. Різниці між топ-2 результатами (якщо < 0.02, модерація потрібна)
        """
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_service, best_score = sorted_scores[0]
        
        # Визначаємо потребу модерації
        needs_moderation = best_score < self.confidence_threshold
        
        # Якщо є більше однієї служби, перевіряємо різницю між топ-2
        if len(sorted_scores) > 1 and not needs_moderation:
            second_score = sorted_scores[1][1]
            score_diff = best_score - second_score
            
            # Якщо різниця між топ-2 дуже мала (< 2%), потрібна модерація
            # бо модель не впевнена яка служба краще підходить
            if score_diff < 0.02:
                needs_moderation = True
                logger.debug(
                    f"Модерація через малу різницю топ-2: "
                    f"{sorted_scores[0][0]} ({best_score:.2%}) vs "
                    f"{sorted_scores[1][0]} ({second_score:.2%}), "
                    f"різниця: {score_diff:.2%}"
                )
        
        return ClassificationResult(
            service=best_service,
            confidence=best_score,
            all_scores=dict(sorted_scores),
            needs_moderation=needs_moderation
        )
    
    def classify(self, text: str) -> ClassificationResult:
        """
        Класифікує звернення громадянина.
        
        Args:
            text: Текст звернення
            
        Returns:
            ClassificationResult з результатами класифікації
        """
        start_time = time.time()
        
        if self.model is None:
            logger.error("Спроба класифікації без завантаженої моделі")
            raise RuntimeError("Модель не завантажена. Викличте load_model() спочатку")
        
        if not text or not text.strip():
            logger.warning("Спроба класифікації порожнього тексту")
            raise ValueError("Текст звернення не може бути порожнім")
        
        if not self.service_embeddings:
            logger.error("Список служб порожній")
            raise RuntimeError("Список служб порожній. Виконайте синхронізацію з бекендом")
        
        text_preview = text[:100] + "..." if len(text) > 100 else text
        logger.debug(f"Класифікація звернення: {text_preview}")
        
        try:
            # Створюємо ембедінг тексту звернення з префіксом "query: "
            # Згідно з документацією: "Use 'query: ' and 'passage: ' for asymmetric tasks such as passage retrieval"
            query_text = f"query: {text.strip()}"
            text_embedding = self.model.encode(query_text, normalize_embeddings=True)
            
            # Обчислюємо схожість з усіма службами
            scores = self._compute_scores(text_embedding)
            
            result = self._create_result(scores)
            
            elapsed_time = time.time() - start_time
            logger.info(
                f"Класифікація: '{result.service}' "
                f"(впевненість: {result.confidence:.2%}, "
                f"модерація: {'так' if result.needs_moderation else 'ні'}, "
                f"час: {elapsed_time:.3f}с)"
            )
            
            if logger.isEnabledFor(logging.DEBUG):
                top_3 = list(result.all_scores.items())[:3]
                logger.debug(f"Топ-3 служби: {', '.join([f'{s}: {c:.2%}' for s, c in top_3])}")
            
            return result
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(f"Помилка класифікації (час: {elapsed_time:.3f}с): {e}", exc_info=True)
            raise
    
    def classify_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """
        Класифікує кілька звернень одночасно (ефективніше для великих обсягів).
        
        Args:
            texts: Список текстів звернень
            
        Returns:
            Список ClassificationResult
        """
        start_time = time.time()
        
        if self.model is None:
            logger.error("Спроба пакетної класифікації без завантаженої моделі")
            raise RuntimeError("Модель не завантажена. Викличте load_model() спочатку")
        
        if not texts:
            logger.warning("Спроба пакетної класифікації з порожнім списком")
            raise ValueError("Список текстів не може бути порожнім")
        
        if not self.service_embeddings:
            logger.error("Список служб порожній для пакетної класифікації")
            raise RuntimeError("Список служб порожній. Виконайте синхронізацію з бекендом")
        
        logger.info(f"Пакетна класифікація {len(texts)} звернень...")
        
        try:
            # Фільтруємо порожні тексти та додаємо префікс
            query_texts = [f"query: {text.strip()}" for text in texts if text and text.strip()]
            
            if not query_texts:
                logger.warning("Всі тексти звернень порожні після фільтрації")
                raise ValueError("Всі тексти звернень порожні")
            
            if len(query_texts) < len(texts):
                logger.warning(f"Відфільтровано {len(texts) - len(query_texts)} порожніх текстів")
            
            # Створюємо ембедінги для всіх текстів одночасно
            text_embeddings = self.model.encode(query_texts, normalize_embeddings=True, show_progress_bar=len(query_texts) > 10)
            
            results = [
                self._create_result(self._compute_scores(text_emb))
                for text_emb in text_embeddings
            ]
            
            elapsed_time = time.time() - start_time
            auto_count = sum(1 for r in results if not r.needs_moderation)
            moderation_count = len(results) - auto_count
            
            logger.info(
                f"Пакетна класифікація завершена: {len(results)} звернень, "
                f"авто: {auto_count}, модерація: {moderation_count}, "
                f"час: {elapsed_time:.3f}с ({elapsed_time/len(results):.3f}с/звернення)"
            )
            
            return results
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(f"Помилка пакетної класифікації (час: {elapsed_time:.3f}с): {e}", exc_info=True)
            raise
    
    def _create_embeddings_for_service(self, description: str) -> np.ndarray:
        """
        Створює масив ембедінгів для служби, розбиваючи опис по ';'.
        """
        examples = [ex.strip() for ex in description.split(';') if ex.strip()]
        if not examples:
            examples = [description]
        
        texts = [f"passage: {example}" for example in examples]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return np.array(embeddings)
    
    def add_service(self, name: str, description: str) -> None:
        """
        Додає нову службу до класифікатора.
        
        Args:
            name: Назва служби
            description: Опис служби (ключові слова, типові звернення, розділені ';')
        """
        if self.model is None:
            raise RuntimeError("Модель не завантажена. Викличте load_model() спочатку")
        
        self.services[name] = description
        self.service_embeddings[name] = self._create_embeddings_for_service(description)
        logger.info(f"Додано службу: {name} ({len(self.service_embeddings[name])} прикладів)")
        
        if self.cache_path:
            self._save_cache()
    
    def update_service_description(self, name: str, additional_text: str) -> None:
        """
        Оновлює опис служби, додаючи новий текст.
        Корисно для покращення класифікації на основі реальних звернень.
        
        Args:
            name: Назва служби
            additional_text: Додатковий текст для опису (можна розділяти ';')
        """
        if self.model is None:
            raise RuntimeError("Модель не завантажена. Викличте load_model() спочатку")
        
        if name not in self.services:
            raise ValueError(f"Служба '{name}' не знайдена")
        
        # Додаємо новий текст через ';' для правильного розбиття
        self.services[name] = f"{self.services[name]}; {additional_text}"
        self.service_embeddings[name] = self._create_embeddings_for_service(self.services[name])
        logger.info(f"Оновлено опис служби: {name} ({len(self.service_embeddings[name])} прикладів)")
        
        if self.cache_path:
            self._save_cache()
    
    def get_top_matches(self, text: str, top_n: int = 3) -> list[tuple[str, float]]:
        """
        Повертає топ-N найбільш ймовірних служб.
        
        Args:
            text: Текст звернення
            top_n: Кількість результатів
            
        Returns:
            Список кортежів (назва_служби, впевненість)
        """
        result = self.classify(text)
        return list(result.all_scores.items())[:top_n]


# ============================================================================
# Приклад використання
# ============================================================================

if __name__ == "__main__":
    # Для тестування потрібно отримати служби з бекенду або використати тестові
    # Приклад з тестовими службами:
    test_services = {
        "Водоканал": "вода водопостачання каналізація труба прорив затоплення кран тече",
        "Електромережі": "світло електрика ліхтар освітлення провід не горить лампа",
        "Благоустрій": "яма дорога тротуар асфальт бордюр лавка зупинка провалля",
    }
    
    # Створюємо класифікатор з тестовими службами
    classifier = CitizenRequestClassifier(
        services=test_services,
        cache_path="embeddings_cache.pkl",
        confidence_threshold=0.80
    )
    
    # Завантажуємо модель
    classifier.load_model()
    
    # Тестові звернення
    test_requests = [
        "На вулиці Шевченка не горять ліхтарі вже тиждень, дуже темно ввечері",
        "У дворі по вулиці Грушевського 15 величезна яма, машина вчора застрягла",
        "З крана тече іржава вода вже третій день, неможливо пити",
        "Біля школи №5 бігає зграя агресивних собак, діти бояться йти на уроки",
        "Не вивозять сміття вже тиждень, контейнери переповнені, все воняє",
        "В квартирі дуже холодно, батареї ледь теплі, а надворі вже мінус",
        "Сусіди зверху шумлять щоночі до 3 години, неможливо спати",
        "Автобус 25 маршруту не їздить за розкладом, чекаємо по 40 хвилин",
        "На розі Соборної та Пушкіна не працює світлофор, аварійна ситуація",
        "Біля будинку росте аварійне дерево, може впасти на машини",
        "Запах газу в підїзді на першому поверсі",
        "Ліфт не працює вже тиждень, бабусі не можуть вийти з дому",
        "Хочу оформити субсидію на комунальні послуги",
        "Коли почнеться опалювальний сезон?",
        "asdfghjkl",  # Тест на незрозумілий текст
        "На вулиці Арселнальній 44 із люка витікає вода",  # Тест на незрозумілий текст

    ]
    
    print("\n" + "=" * 100)
    print("РЕЗУЛЬТАТИ КЛАСИФІКАЦІЇ")
    print("=" * 100 + "\n")
    
    for request in test_requests:
        result = classifier.classify(request)
        
        # Форматуємо вивід
        status = "⚠️  МОДЕРАЦІЯ" if result.needs_moderation else "✅ AUTO"
        print(f"Звернення: {request[:70]}...")
        print(f"  → Служба: {result.service}")
        print(f"  → Впевненість: {result.confidence:.2%}")
        print(f"  → Статус: {status}")
        
        # Показуємо топ-3 альтернативи
        alternatives = list(result.all_scores.items())[1:4]
        if alternatives:
            alt_str = ", ".join([f"{s}: {c:.2%}" for s, c in alternatives])
            print(f"  → Альтернативи: {alt_str}")
        print()
    
    print("=" * 100)