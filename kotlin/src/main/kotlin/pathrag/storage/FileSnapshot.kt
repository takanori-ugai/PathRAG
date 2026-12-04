package pathrag.storage

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.longOrNull
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption

/** Publish a new in-memory snapshot only after its file has been replaced successfully. */
internal class FileSnapshot<T : Any>(
    config: Map<String, Any?>,
    filename: String,
    private val empty: T,
    private val encode: (T) -> String,
    private val decode: (String) -> T,
) {
    private val mutex = Mutex()
    private val path =
        (config["working_dir"] as? String)?.takeIf { it.isNotBlank() }?.let { directory ->
            require(Path.of(filename).fileName.toString() == filename) { "Invalid storage filename: $filename" }
            Path.of(directory, "pathrag-kotlin", filename).toAbsolutePath().normalize()
        }

    @Volatile
    var value: T = path?.let(::load) ?: empty
        private set

    suspend fun update(change: (T) -> T) {
        mutex.withLock {
            val file = path
            if (file == null) {
                value = change(value)
            } else {
                withContext(Dispatchers.IO) {
                    val lockPath = file.resolveSibling("${file.fileName}.lock")
                    Files.createDirectories(file.parent)
                    // File locks coordinate across JVMs; the monitor also covers overlapping locks inside one JVM.
                    synchronized(fileLocks[(lockPath.hashCode() and Int.MAX_VALUE) % fileLocks.size]) {
                        FileChannel.open(lockPath, StandardOpenOption.CREATE, StandardOpenOption.WRITE).use { channel ->
                            channel.lock().use {
                                val current = load(file)
                                val next = change(current)
                                if (next != current) write(file, encode(next))
                                value = next
                            }
                        }
                    }
                }
            }
        }
    }

    // Report the path for failures from both filesystem access and the storage-specific decoder.
    @Suppress("TooGenericExceptionCaught")
    private fun load(file: Path): T {
        if (Files.notExists(file)) return empty
        return try {
            decode(Files.readString(file))
        } catch (e: Exception) {
            throw IllegalStateException("Could not load PathRAG storage file $file", e)
        }
    }

    private fun write(
        file: Path,
        content: String,
    ) {
        val temp = Files.createTempFile(file.parent, ".pathrag-", ".tmp")
        try {
            FileChannel.open(temp, StandardOpenOption.WRITE).use { channel ->
                val bytes = ByteBuffer.wrap(content.toByteArray(Charsets.UTF_8))
                while (bytes.hasRemaining()) channel.write(bytes)
                channel.force(true)
            }
            Files.move(temp, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } finally {
            Files.deleteIfExists(temp)
        }
    }

    private companion object {
        val fileLocks = Array(64) { Any() }
    }
}

internal fun storageJson(value: Any?): JsonElement =
    when (value) {
        null -> {
            JsonNull
        }

        is JsonElement -> {
            value
        }

        is String -> {
            JsonPrimitive(value)
        }

        is Boolean -> {
            JsonPrimitive(value)
        }

        is Number -> {
            JsonPrimitive(value)
        }

        is Map<*, *> -> {
            JsonObject(
                value.entries.associate { (key, element) ->
                    require(key is String) { "Storage object keys must be strings" }
                    key to storageJson(element)
                },
            )
        }

        is Iterable<*> -> {
            JsonArray(value.map(::storageJson))
        }

        is Array<*> -> {
            JsonArray(value.map(::storageJson))
        }

        is DoubleArray -> {
            JsonArray(value.map(::JsonPrimitive))
        }

        is IntArray -> {
            JsonArray(value.map(::JsonPrimitive))
        }

        is LongArray -> {
            JsonArray(value.map(::JsonPrimitive))
        }

        is FloatArray -> {
            JsonArray(value.map(::JsonPrimitive))
        }

        else -> {
            throw IllegalArgumentException("Unsupported storage value: ${value.javaClass.name}")
        }
    }

internal fun storageValue(value: JsonElement): Any? =
    when (value) {
        JsonNull -> {
            null
        }

        is JsonObject -> {
            value.mapValues { storageValue(it.value) }
        }

        is JsonArray -> {
            value.map(::storageValue)
        }

        is JsonPrimitive -> {
            if (value.isString) {
                value.content
            } else {
                value.booleanOrNull ?: value.intOrNull ?: value.longOrNull ?: value.doubleOrNull
                    ?: error("Unsupported JSON primitive: $value")
            }
        }
    }
