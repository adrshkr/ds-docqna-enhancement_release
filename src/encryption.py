import logging
from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)

cipher_suite = None


def initialize_cipher_suite(key):
    """
    Initialize the cipher suite using the key.

    This function should be called within an application context.
    """
    crypto_key = key
    global cipher_suite

    if crypto_key:
        try:
            # Encode the key and initialize the cipher suite
            byte_key = crypto_key.encode("utf-8")
            cipher_suite = Fernet(byte_key)
            logger.info("Crypto key configured successfully.")
        except Exception as e:
            logger.error(f"Failed to configure the crypto key: {str(e)}")
            raise
    else:
        logger.error("key is not set. Encryption setup failed.")
        raise RuntimeError("key is required for encryption.")


def encryption(message):
    """
    Encrypts a message using the configured Fernet cipher suite.

    :param message: The plaintext message to be encrypted.
    :return: The encrypted message as a UTF-8 string.
    """
    if cipher_suite is None:
        raise RuntimeError(
            "Cipher suite is not initialized. Call `initialize_cipher_suite` first."
        )

    try:
        logger.debug("Encrypting message.")
        bytes_message = message.encode("utf-8")
        encrypted_message = cipher_suite.encrypt(bytes_message)
        logger.info("Message encrypted successfully.")
        return encrypted_message.decode("utf-8")
    except Exception as e:
        logger.error(f"Encryption failed: {str(e)}")
        raise


def decryption(encrypted_message):
    """
    Decrypts an encrypted message using the configured Fernet cipher suite.

    :param encrypted_message: The encrypted message as a UTF-8 string.
    :return: The decrypted plaintext message, or None if the input is invalid.
    """
    if cipher_suite is None:
        raise RuntimeError(
            "Cipher suite is not initialized. Call `initialize_cipher_suite` first."
        )

    if encrypted_message:
        try:
            logger.debug("Decrypting message.")
            bytes_encrypted_message = encrypted_message.encode("utf-8")
            decrypted_message = cipher_suite.decrypt(bytes_encrypted_message)
            logger.info("Message decrypted successfully.")
            return decrypted_message.decode("utf-8")
        except Exception as e:
            logger.error(f"Decryption failed: {str(e)}")
            raise
    else:
        logger.warning("Decryption called with an empty message.")
        return None